"""Slices of a dataset: zones made of the pieces a plane leaves of other zones.

An isosurface is made the same way, of the pieces a variable's value leaves:
its surfaces are triangles facing the way the variable grows, and it is cut
again at each time, as the values change.

The geometry is in :mod:`tecio._cut`. Here the pieces become zones:

- ``group="zone"``: one zone per zone cut, with its title, time, strand and
  auxiliary data. An ordered zone gives an ordered slice where one index
  crosses the plane once on every line.
- ``group="all"``: one zone per time, of every zone cut at that time, points
  of different zones joined where each coordinate differs by roundoff of their
  nodes, or by the ``tolerance`` given, each to the nearest point of each
  other zone only; within a zone, cells join only at nodes they share. A
  joined point takes the first finite value of its zones, taken in strand
  order, with a warning where those values differ. Its strand is
  that of the zones it is cut from: a time cutting other zones gives another.
- ``group="region"``: as ``"all"``, one zone per connected region. A region is
  known by the strands of the zones it is cut from, so it keeps its strand
  whatever order the zones come in.

Surfaces cut from volumes are FEQUADRILATERAL zones, triangles as quadrilaterals
with a repeated node, and FEPOLYGON zones when cut from polyhedra. Lines cut from
surfaces are ordered when they chain into one line, FELINESEG zones otherwise.
Points are an I-ordered zone.

A cut depends on the grid only, so zones of a grid that does not move are cut
once: the slices of every time share their grid and connectivity. A zone lying in
a plane is kept whole for the next plane, so a line on a surface is found.

Each slice records in its auxiliary data ``SliceCells``, a digest of the edges and
cells its points and cells come from. On a moving mesh the cut may go through
other cells at other times; such slices are still a series of slices, but their
points do not correspond, and ``stack_time`` and ``time_series`` refuse them.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy import sparse

from . import _cut
from ._constants import ValueLocation, ZoneType
from ._cut import FloatArray, IntArray, Piece, Source
from ._nondim import NondimState, get_state, set_state

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

GROUPS = ("zone", "all", "region")
Plane = tuple[tuple[float, ...], float]
CELLS_AUX = "SliceCells"  # the digest of where a slice's points and cells come from


@dataclass
class Cut:
    """One slice: planes cut one after another, and how to name the result.

    Or one isosurface: with *iso*, the zones are cut where a variable takes a
    value, and *planes* are not used.
    """

    planes: list[Plane]
    label: str
    clip: list[Plane] = field(default_factory=list)  # keep the positive side
    direction: tuple[float, ...] | None = None  # orient lines along it
    iso: tuple[str, float] | None = None  # variable and value

    @property
    def kind(self) -> str:
        """What the cut makes, to name its zones."""
        return "Slice" if self.iso is None else "Isosurface"


@dataclass
class Member:
    """A piece of one zone, as part of an output zone."""

    zone: Zone
    piece: Piece
    index: int = 0  # of the zone in its dataset
    rounding: FloatArray | None = None  # of each coordinate of each point

    @property
    def identity(self) -> tuple[int, int]:
        """What the zone is over time: its strand, or its index if static."""
        strand = self.zone.strand_id
        return (0, strand) if strand else (1, self.index)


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
    # Points and cells joined from several: (output, gathered) pairs, by priority
    point_pairs: tuple[IntArray, IntArray] | None = None
    cell_pairs: tuple[IntArray, IntArray] | None = None
    region: tuple[Any, ...] = ()  # what the region is cut from, to order regions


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
    tolerance: float = 0.0,
) -> Dataset:
    """Return a dataset of the slices *cuts* of the zones.

    Points of different zones join where each coordinate differs by roundoff
    of their nodes, or by *tolerance*.

    Raises:
        ValueError: If *group* is unknown, the grid is not set, or *tolerance*
            is negative or not finite.
    """
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}, got {group!r}.")
    tolerance = float(tolerance)
    if not (np.isfinite(tolerance) and tolerance >= 0.0):
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}.")
    grid = tuple(ds.grid)
    if not grid:
        raise ValueError("Set the grid first, ds.set_grid(...).")
    picked = pick_zones(ds, zones, grid)
    sources: dict[int, Source] = {}
    pieces: dict[tuple[Any, ...], Piece | None] = {}
    roundings: dict[int, FloatArray] = {}
    strands = _Strands(strand_id)
    out = ds.select(zones=[])
    names = list(ds.variable_names)
    memo: dict[tuple[Any, ...], npt.NDArray[Any]] = {}
    shapes: dict[tuple[Any, ...], list[Shape]] = {}
    differ: set[str] = set()

    def piece_of(index: int, number: int, cut: Cut) -> Piece | None:
        zone = ds.zones[index]
        ordered = allow_ordered and not _has_cell_values(zone)
        key = (_grid_key(zone, grid), number, ordered, _field_key(zone, cut))
        if key not in pieces:
            src = sources.get(index) or sources.setdefault(
                index, _cut.source_of(zone, grid)
            )
            pieces[key] = piece = _cut_all(src, cut, ordered)
            if piece is not None:
                roundings[id(piece)] = _node_rounding(piece.weights, src.grid)
        return pieces[key]

    for number, cut in enumerate(cuts):
        if group == "zone":
            for index in picked:
                piece = piece_of(index, number, cut)
                if piece is None:
                    continue
                zone = ds.zones[index]
                members = [Member(zone, piece, index, roundings[id(piece)])]
                found = _shapes(members, cut, (id(piece),), "zone", shapes, tolerance)
                gathered: dict[tuple[Any, ...], Any] | None = (
                    {} if len(found) > 1 else None
                )
                for part, shape in enumerate(found):
                    strand = strands.of((number, zone.strand_id), zone.strand_id)
                    aux = dict(zone.auxdata.items())
                    aux[cut.kind] = cut.label
                    aux[CELLS_AUX] = _digest(members, "zone", part)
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
                            differ,
                            gathered,
                        )
                    )
            continue
        for time, indices in _by_time(ds, picked):
            members = []
            for index in indices:
                piece = piece_of(index, number, cut)
                if piece is not None:
                    members.append(
                        Member(ds.zones[index], piece, index, roundings[id(piece)])
                    )
            if not members:
                continue
            key = tuple(id(m.piece) for m in members)
            found = _shapes(members, cut, key, group, shapes, tolerance)
            identities = [m.identity for m in members]
            ranked = (
                _rank_regions(found, identities)
                if group == "region"
                else [
                    (shape, ("all", tuple(sorted(set(identities))), n))
                    for n, shape in enumerate(found)
                ]
            )
            # The values of all the pieces, each shape taking its own from them
            gathered = {} if len(found) > 1 else None
            for region, (shape, name) in enumerate(ranked):
                label = f"{cut.kind}: {cut.label}"
                if group == "region" and len(found) > 1:
                    label += f", region {region + 1}"
                static = time is None
                strand = 0 if static else strands.of((number, name), 1)
                aux = {cut.kind: cut.label, CELLS_AUX: _digest(members, group, region)}
                out.add_zone(
                    _zone(
                        label,
                        members,
                        shape,
                        names,
                        0.0 if static else time,
                        strand,
                        aux,
                        memo,
                        differ,
                        gathered,
                    )
                )
    if differ:
        what = "plane" if all(c.iso is None for c in cuts) else "isosurface"
        warnings.warn(
            f"Zones cut by the {what} meet at points where their values of "
            f"{sorted(differ)} differ: a joined point keeps the first zone's value. "
            "Use group='zone' to keep each zone's values.",
            stacklevel=3,
        )
    return out


def _rank_regions(
    found: Sequence[Shape], identities: Sequence[tuple[int, int]]
) -> list[tuple[Shape, tuple[Any, ...]]]:
    """Return the regions in a lasting order, each with a name for its strand.

    A region is named by the zones it is cut from, and among regions of the same
    zones by its rank in the order of its first source cell. The name stays the
    same over time whatever order the zones come in.
    """
    named = []
    for shape in found:
        members, first = shape.region or ((), ())
        sources = tuple(sorted({identities[m] for m in members}))
        cell = (identities[first[0]], first[1]) if first else ()
        named.append((sources, cell, shape))
    named.sort(key=lambda item: (item[0], item[1]))
    out, seen = [], {}
    for sources, _, shape in named:
        rank = seen.get(sources, 0)
        seen[sources] = rank + 1
        out.append((shape, (sources, rank)))
    return out


def _digest(members: Sequence[Member], group: str, rank: int) -> str:
    """Return the digest of an output zone: the cuts of its zones, and its rank.

    The members are in strand order, so their positions say which zone is
    which. Their strand numbers stay out: a file writing each sample as its own
    strand has the same cuts under other numbers.
    """
    parts: list[Any] = [group, rank, len(members)]
    for member in members:
        parts.append(member.piece.digest)
    return _cut.digest(*parts)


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
    ds: Dataset, picked: Sequence[int], picked_order: bool = False
) -> list[tuple[float | None, list[int]]]:
    """Return the zones by time, static zones in every time.

    Static zones hold at every time, so they join the transient zones of each
    time, as Tecplot shows them, after them. Without transient zones they are
    one group, of no time. The zones of a time are in strand order, or with
    *picked_order* in the order their strands first come in *picked*: the same
    at every time whatever the order of the zones.
    """
    static = [n for n in picked if ds.zones[n].strand_id == 0]
    times: dict[float, list[int]] = {}
    rank: dict[int, int] = {}
    for n in picked:
        zone = ds.zones[n]
        if zone.strand_id != 0:
            times.setdefault(zone.solution_time, []).append(n)
            rank.setdefault(zone.strand_id, len(rank))
    if not times:
        return [(None, static)] if static else []

    def key(n: int) -> int:
        strand = ds.zones[n].strand_id
        return rank[strand] if picked_order else strand

    return [
        (time, [*sorted(indices, key=key), *static])
        for time, indices in sorted(times.items())
    ]


def _field_key(zone: Zone, cut: Cut) -> Any:
    """Return what decides an isosurface of *zone* besides its grid: the values."""
    if cut.iso is None:
        return None
    var = zone._vars[_cut.var_position(zone, cut.iso[0])]
    return (id(var._values), var._location)


def _field(zone: Zone, name: str, value: float) -> FloatArray | None:
    """Return a variable less *value* at the nodes, ``None`` if it is passive.

    Cell-centered values go to the nodes as the averages of the cells around.
    """
    var = zone._vars[_cut.var_position(zone, name)]
    if var._values is None:
        return None
    values = var._values
    if var._location is not ValueLocation.NODAL:
        values = np.asarray(zone[name].as_nodal())
    return np.ravel(values, order="F").astype(np.float64) - value


def _cut_all(src: Source, cut: Cut, ordered: bool) -> Piece | None:
    """Cut a zone by each plane of *cut* in turn, then clip it.

    Or, for an isosurface, where its variable takes its value.

    A zone or piece lying in a plane already meets it: it stays as it is for the
    next plane, so a line on a surface is the surface cut by the other plane.
    A line along an edge of a volume can have a plane that only touches the
    volume there, as along the edge of a box turned 45 degrees about it: the
    other plane, or the planes halfway between them, which hold the same line,
    cut it first. Where the first plane cuts some cells of a zone and only
    touches others along the line, apart from them, those pieces are added from
    the other planes.

    Returns:
        The piece left, ``None`` if a plane misses the zone, or the zone lies in
        every plane.
    """
    if cut.iso is not None:
        f = _field(src.zone, *cut.iso)
        return None if f is None else _cut.cut_field(src, f, ordered)
    planes = list(cut.planes)
    found = _cut_planes(src, planes, ordered)
    if isinstance(found, _cut.Touch) and len(planes) == 2:
        for other in _other_planes(planes):
            found = _cut_planes(src, other, ordered)
            if not isinstance(found, _cut.Touch):
                break
    piece = None if found is None or isinstance(found, _cut.Touch) else found
    piece = _clip(piece, cut)
    if len(planes) == 2 and cut.clip and cut.direction is not None:
        piece = _touched(src, cut, ordered, piece)
    return piece


def _clip(piece: Piece | None, cut: Cut) -> Piece | None:
    """Return the part of *piece* on the positive side of the clip planes of *cut*."""
    for normal, offset in cut.clip:
        if piece is None:
            return None
        if piece.dimension == 0:
            piece = _cut.clip_points(piece, normal, offset)
        else:
            piece = _cut.clip_lines(piece, normal, offset)
    return piece


def _other_planes(
    planes: Sequence[tuple[Any, float]],
) -> list[list[tuple[Any, float]]]:
    """Return other pairs of planes holding the line of two: swapped, and halfway."""
    (n1, o1), (n2, o2) = planes
    half = np.sqrt(0.5)
    a, b = np.asarray(n1, dtype=np.float64), np.asarray(n2, dtype=np.float64)
    plus = (tuple(half * (a + b)), half * (o1 + o2))
    minus = (tuple(half * (a - b)), half * (o1 - o2))
    return [[planes[1], planes[0]], [plus, minus], [minus, plus]]


def _touched(src: Source, cut: Cut, ordered: bool, piece: Piece | None) -> Piece | None:
    """Add the pieces of a line in cells its first plane only touches.

    A zone can hold a line along an edge of some of its cells, as of a box
    turned about the line, where the first plane only touches them, while it
    cuts other cells, apart from them. A stretch of the line between two nodes
    on it, within its ends, in no piece of it shows such cells, whether the
    nodes are within the ends or past them: the line is cut there by other
    planes through it, and the pieces of them not in *piece* added. Only where
    there are such stretches.

    Returns:
        *piece* with the pieces added.
    """
    ((n1, o1), (n2, o2)), (clip, start) = cut.planes, cut.clip[0]
    f = src.plane(n1, o1)
    idx = np.flatnonzero(np.abs(f) <= _cut._on_plane(src.arithmetic, n1, o1))
    if not len(idx):
        return piece
    # The other plane and the distance along the line at those nodes only
    xyz = [np.asarray(g[idx], dtype=np.float64) for g in src.grid]
    f2 = sum((c * v for c, v in zip(n2, xyz, strict=True)), np.full(len(idx), o2))
    on = np.abs(f2) <= _cut._on_plane(src.arithmetic, n2, o2)
    if not on.any():
        return piece
    t = sum(
        (c * v[on] for c, v in zip(clip, xyz, strict=True)), np.full(on.sum(), start)
    )
    length = cut.clip[1][1] + start  # end . unit - start . unit
    tol = 64 * float(np.finfo(np.float64).eps) * (abs(start) + abs(length) + 1.0)
    # The middle of each stretch between nodes next along the line, within its
    # ends: an edge of a cell the line runs along may be there
    t = np.unique(t)
    lo, hi = np.maximum(t[:-1], 0.0), np.minimum(t[1:], length)
    t = 0.5 * (lo + hi)[hi - lo > tol]
    for other in _other_planes(cut.planes):
        missing = ~_covered(t, piece, clip, start, tol)
        if not missing.any():
            break
        t = t[missing]
        found = _cut_planes(src, other, ordered)
        if found is None or isinstance(found, _cut.Touch):
            continue
        piece = _add_new(piece, _clip(found, cut), clip, start, tol, src.grid)
    return piece


def _intervals(
    piece: Piece, clip: Sequence[float], start: float
) -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
    """Return where each segment of a line piece starts and ends along the line.

    Returns:
        The lower and upper distances, and the segments and their cells.
    """
    segments = np.concatenate([c for c, _ in piece.fe_cells()])
    owners = np.concatenate([o for _, o in piece.fe_cells()])
    t = piece.coords @ np.asarray(clip, dtype=np.float64) + start
    lo, hi = t[segments].min(axis=1), t[segments].max(axis=1)
    return lo, hi, segments, owners


def _covered(
    t: FloatArray, piece: Piece | None, clip: Sequence[float], start: float, tol: float
) -> npt.NDArray[np.bool_]:
    """Return which distances *t* along the line are within a segment of *piece*."""
    if piece is None or not len(t):
        return np.zeros(len(t), dtype=bool)
    lo, hi, _, _ = _intervals(piece, clip, start)
    order = np.argsort(lo)
    lo, top = lo[order], np.maximum.accumulate(hi[order])
    k = np.searchsorted(lo, t + tol, side="right") - 1
    return (k >= 0) & (top[np.maximum(k, 0)] >= t - tol)


def _add_new(
    piece: Piece | None,
    other: Piece | None,
    clip: Sequence[float],
    start: float,
    tol: float,
    grid: Sequence[Any],
) -> Piece | None:
    """Return *piece* with the segments of *other* along the line it has not.

    *tol* along the line finds the stretches *piece* misses. A point of *other*
    is an end of a segment of *piece* only if it is the end nearest along the
    line, the two come from a node in common, every coordinate of the two
    differs by roundoff of the nodes of *grid* they come from, and no point of
    *other* nearer joins that end: cells that touch
    without sharing nodes stay apart, as in any cut of one zone, and a gap stays
    a gap however far the mesh is moved. Points elsewhere in *piece* play no
    part.
    """
    if other is None:
        return piece
    lo, hi, segments, owners = _intervals(other, clip, start)
    keep = (hi - lo > tol) & ~_covered(0.5 * (lo + hi), piece, clip, start, tol)
    if not keep.any():
        return piece
    segments, owners = segments[keep], owners[keep]
    used, local = np.unique(segments, return_inverse=True)
    local = local.reshape(segments.shape)
    if piece is None:
        return Piece(
            sparse.csr_array(other.weights[used]),
            other.coords[used],
            1,
            [(local, owners)],
            precision=other.precision,
        )
    count = piece.num_points
    rep = _at_ends(piece, other.coords[used], clip, start)
    near = np.flatnonzero(rep >= 0)
    if len(near):
        wa, wb = piece.weights[rep[near]], other.weights[used[near]]
        a, b = piece.coords[rep[near]], other.coords[used[near]]
        bound = np.maximum(_node_rounding(wa, grid), _node_rounding(wb, grid))
        same = (np.abs(a - b) <= bound).all(axis=1)
        same &= _shared_node(wa, wb)
        rep[near[~same]] = -1
        # one point at most to an end: the nearest, so no two points become one
        distance = np.sqrt(((a - b) ** 2).sum(axis=1))
        joined = np.flatnonzero(same)
        order = joined[np.lexsort((joined, distance[joined], rep[near[joined]]))]
        ends = rep[near[order]]
        rep[near[order[1:][ends[1:] == ends[:-1]]]] = -1
    new = rep < 0
    index = np.where(new, count + np.cumsum(new) - 1, rep)
    cells = [*piece.fe_cells(), (index[local], owners)]
    weights = sparse.csr_array(sparse.vstack([piece.weights, other.weights[used[new]]]))
    coords = np.vstack([piece.coords, other.coords[used[new]]])
    return Piece(weights, coords, 1, cells, precision=piece.precision)


_EPS = float(np.finfo(np.float64).eps)
_JOIN = 16.0  # roundings of a node coordinate two points at one place may differ by


def _node_scale(weights: Any, grid: Sequence[Any]) -> FloatArray:
    """Return the largest magnitude of each coordinate of the nodes of each point."""
    weights = sparse.csr_array(weights)
    rows = np.repeat(np.arange(weights.shape[0]), np.diff(weights.indptr))
    scale = np.zeros((weights.shape[0], len(grid)))
    for axis, g in enumerate(grid):
        values = np.abs(np.asarray(g)[weights.indices]).astype(np.float64)
        np.maximum.at(scale[:, axis], rows, values)
    return scale


def _node_rounding(weights: Any, grid: Sequence[Any]) -> FloatArray:
    """Return how far each coordinate of each point may be off by rounding.

    That is the rounding of float64 arithmetic, and a few roundings of the
    stored coordinates, at the largest magnitude of the nodes of the point: two
    zones storing one face in float32 may differ there by a rounding or two.
    """
    stored = np.array([
        _cut._ROUNDINGS * float(np.finfo(g.dtype).eps)
        if np.issubdtype(np.asarray(g).dtype, np.floating)
        else 0.0
        for g in grid
    ])
    return _node_scale(weights, grid) * (_JOIN * _EPS + stored)


def _shared_node(a: Any, b: Any) -> npt.NDArray[np.bool_]:
    """Return which rows of weights *a* and *b* use a node in common."""
    a, b = sparse.csr_array(a), sparse.csr_array(b)
    ones = [
        sparse.csr_array((np.ones(w.nnz), w.indices, w.indptr), shape=w.shape)
        for w in (a, b)
    ]
    return np.asarray(ones[0].multiply(ones[1]).sum(axis=1)).ravel() > 0


def _at_ends(
    piece: Piece, coords: FloatArray, clip: Sequence[float], start: float
) -> IntArray:
    """Return for each point the end of a segment of *piece* nearest along the line.

    -1 where *piece* has no segment.
    """
    _, _, segments, _ = _intervals(piece, clip, start)
    ends = np.unique(segments)
    if not len(ends):
        return np.full(len(coords), -1, dtype=np.int64)
    unit = np.asarray(clip, dtype=np.float64)
    t_ends = piece.coords[ends] @ unit + start
    order = np.argsort(t_ends)
    ends, t_ends = ends[order], t_ends[order]
    t = coords @ unit + start
    k = np.searchsorted(t_ends, t)
    below, above = np.maximum(k - 1, 0), np.minimum(k, len(ends) - 1)
    nearest = np.where(t - t_ends[below] <= t_ends[above] - t, below, above)
    return ends[nearest].astype(np.int64)


def _cut_planes(
    src: Source, planes: Sequence[tuple[Any, float]], ordered: bool
) -> Piece | _cut.Touch | None:
    """Cut a zone by *planes* in turn.

    Returns:
        The piece, ``None`` if a plane misses the zone or it lies in every plane,
        or :data:`~tecio._cut.TOUCH` if the first plane only touches the zone.
    """
    piece: Piece | None = None
    for normal, offset in planes:
        if piece is None:
            found = _cut.cut_source(src, normal, offset, ordered)
            if isinstance(found, _cut.Touch):
                return found
        else:
            found = _cut.cut_piece(piece, normal, offset)
        if found is None:
            return None
        if not isinstance(found, _cut.Within):
            piece = found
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
    tolerance: float = 0.0,
) -> list[Shape]:
    """Return the output zones of *members*, from the cache for a known piece."""
    full = (*key, group)
    if full not in cache:
        cache[full] = _make_shapes(members, cut, group, tolerance)
    return cache[full]


def _make_shapes(
    members: Sequence[Member], cut: Cut, group: str, tolerance: float = 0.0
) -> list[Shape]:
    pieces = [m.piece for m in members]
    first = pieces[0]
    if len(pieces) == 1 and first.dims is not None and first.dimension > 0:
        shape = Shape(ZoneType.ORDERED, np.arange(first.num_points), dims=first.dims)
        shape.region = ((0,), (0, 0))
        return [shape]
    coords, cells, dimension = _gather(pieces)
    member_of, source_cell = _cell_sources(pieces)
    # An isosurface's triangles face the way its field grows before they join:
    # two at the same points facing apart, as along a ridge, are not repeats
    oriented = cut.iso is not None and dimension == 2
    if oriented:
        up = np.concatenate([
            np.zeros_like(p.coords) if p.up is None else p.up for p in pieces
        ])
        cells = [_oriented(c, o, coords, up) for c, o in cells]
    rep = None
    duplicates = None
    if len(pieces) > 1:
        rep = _join(members, coords, tolerance)
        cells, duplicates = _distinct(
            [(rep[c], o) for c, o in cells], member_of, oriented
        )
    if dimension == 0:
        point_cells = np.concatenate([o for _, o in cells])
        points = np.concatenate([c[:, 0] for c, _ in cells])
        keep, where = np.unique(points, return_index=True)
        if cut.direction is not None:
            order = np.argsort(coords[keep] @ np.asarray(cut.direction), kind="stable")
            keep, where = keep[order], where[order]
        found = [
            Shape(
                ZoneType.ORDERED,
                keep,
                cell_take=point_cells[where],
                dims=(len(keep),),
                nodal_cells=True,
            )
        ]
    elif dimension == 1:
        found = _line_shapes(coords, cells, cut, group, len(coords))
    elif oriented:
        found = _surface_shapes(coords, cells, cut, group, False, triangles=True)
    else:
        found = _surface_shapes(
            coords, cells, cut, group, all(p.polygons for p in pieces)
        )
    # Sorted once for every shape: each finds its own in them
    by_rep = by_kept = None
    if rep is not None:
        order = np.argsort(rep, kind="stable")
        by_rep = rep[order], order
    if duplicates is not None:
        dropped, kept = duplicates
        order = np.argsort(kept, kind="stable")
        by_kept = kept[order], dropped[order]
    for shape in found:
        shape.region = _region_of(shape, member_of, source_cell)
        if by_rep is not None:
            shape.point_pairs = _joined(shape.take, by_rep)
            if shape.cell_take is not None and by_kept is not None:
                shape.cell_pairs = _joined_cells(shape.cell_take, by_kept)
    return found


def _join(members: Sequence[Member], coords: FloatArray, tolerance: float) -> IntArray:
    """Return for each point the first point of another member at its place.

    Points of two members may join where each coordinate differs by at most
    the rounding along it of the nodes either point comes from
    (:func:`_node_rounding`), or by *tolerance*: zones may store coordinates
    in different precisions. Of these, a point joins only the nearest point,
    by Euclidean distance, of each other member, and only if it is the nearest
    of its own member to that point too, so exact matches win and a joined
    point is never two points of a member: points of one member are apart, as
    within a zone only shared nodes join cells. The test is local, so
    extending a slice, moving the mesh, or a zone far away changes nothing.
    """
    count = len(coords)
    member = np.repeat(np.arange(len(members)), [m.piece.num_points for m in members])
    rounding = np.concatenate([
        m.rounding if m.rounding is not None else _JOIN * _EPS * np.abs(m.piece.coords)
        for m in members
    ])
    bound = np.maximum(rounding, tolerance)
    a, b = _near_pairs(coords, bound, member, len(members))
    delta = np.abs(coords[a] - coords[b])
    ok = (delta <= np.maximum(bound[a], bound[b])).all(axis=1)
    # rank by Euclidean distance: the largest coordinate difference ties often
    a, b, distance = a[ok], b[ok], np.sqrt((delta[ok] ** 2).sum(axis=1))
    a, b, distance = _mutual_nearest(a, b, distance, member, count)
    labels = _cut._components(a, b, count)
    mixed = _mixed(labels, member)
    if mixed.any():  # those joined again, nearest first; the rest stay
        redo = mixed[labels[a]]
        again = _greedy(a[redo], b[redo], distance[redo], member, count)
        labels = np.where(mixed[labels], count + again, labels)
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return first[inverse.ravel()].astype(np.int64)


def _near_pairs(
    coords: FloatArray, bound: FloatArray, member: IntArray, count: int
) -> tuple[IntArray, IntArray]:
    """Return pairs of points of two members that may be at one place, each way.

    A pair may be at one place if along every axis the points are within the
    sum of their bounds. Each member's points in the overlaps of its box with
    those of the later members, grown by their largest bounds, are searched
    against the points of those members: points of one member are never
    paired. Boxes are grown outward a little more, against rounding: the
    caller tests the pairs.
    """
    empty = np.zeros(0, np.int64)
    starts = np.searchsorted(member, np.arange(count + 1))
    spans = [np.arange(starts[m], starts[m + 1]) for m in range(count)]
    present = [m for m in range(count) if len(spans[m])]
    if len(present) < 2:
        return empty, empty
    lo = np.array([coords[spans[m]].min(axis=0) for m in present])
    hi = np.array([coords[spans[m]].max(axis=0) for m in present])
    grow = np.array([bound[spans[m]].max(axis=0) for m in present])
    found_a, found_b = [], []
    for n, m in enumerate(present):
        # each member against the points of the later ones in the overlaps
        reach = grow[n] + grow
        box_lo, box_hi = _outward(
            np.maximum(lo[n], lo) - reach, np.minimum(hi[n], hi) + reach
        )
        meets = np.asarray((box_lo <= box_hi).all(axis=1))
        meets[: n + 1] = False
        if not meets.any():
            continue
        near = np.flatnonzero(meets)
        ours = spans[m][
            _inside(
                coords[spans[m]], box_lo[near].min(axis=0), box_hi[near].max(axis=0)
            )
        ]
        targets = np.concatenate([spans[present[k]] for k in near])
        if len(ours):
            i, j = _within(coords, bound, ours, targets)
            found_a.append(i)
            found_b.append(j)
    if not found_a:
        return empty, empty
    a, b = np.concatenate(found_a), np.concatenate(found_b)
    return np.r_[a, b], np.r_[b, a]


def _outward(lo: FloatArray, hi: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return a box grown by a few roundings of its own bounds."""
    pad = 4.0 * _EPS * np.maximum(np.abs(lo), np.abs(hi))
    return lo - pad, hi + pad


def _inside(
    points: FloatArray, lo: FloatArray, hi: FloatArray
) -> npt.NDArray[np.bool_]:
    return np.asarray(((points >= lo) & (points <= hi)).all(axis=1))


def _exponent(radius: FloatArray) -> IntArray:
    """Return the binary exponent of each radius, the least int32 for zero."""
    exponent = np.frexp(radius)[1].astype(np.int64)
    return np.where(radius > 0.0, exponent, np.iinfo(np.int32).min)


@dataclass
class _Group:
    """Points whose bounds are within a factor 2, their box and largest bounds."""

    points: IntArray
    lo: FloatArray
    hi: FloatArray
    reach: FloatArray


def _groups(
    coords: FloatArray, bound: FloatArray, points: IntArray, key: IntArray
) -> list[_Group]:
    """Return *points* grouped by *key*, an integer or a row of them per point."""
    if not len(points):
        return []
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    inverse = inverse[order]
    cuts = np.flatnonzero(np.r_[True, inverse[1:] != inverse[:-1], True])
    groups = []
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        picked = points[order[start:stop]]
        place = coords[picked]
        groups.append(
            _Group(
                picked, place.min(axis=0), place.max(axis=0), bound[picked].max(axis=0)
            )
        )
    return groups


def _meeting(ones: list[_Group], others: list[_Group]) -> list[tuple[int, int]]:
    """Return the pairs of groups whose boxes are within the sum of their bounds."""
    if not ones or not others:
        return []
    lo = np.array([g.lo for g in others])
    hi = np.array([g.hi for g in others])
    reach = np.array([g.reach for g in others])
    pairs = []
    for n, g in enumerate(ones):
        grow = g.reach + reach
        box_lo, box_hi = _outward(
            np.maximum(g.lo, lo) - grow, np.minimum(g.hi, hi) + grow
        )
        meets = np.flatnonzero((box_lo <= box_hi).all(axis=1))
        pairs.extend((n, int(k)) for k in meets)
    return pairs


_CROWD = 8  # candidates per point in their cubes beyond which axes are searched apart
_SPREAD = 8  # visits per point of groups meeting beyond which axes are searched apart


def _within(
    coords: FloatArray, bound: FloatArray, one: IntArray, other: IntArray
) -> tuple[IntArray, IntArray]:
    """Return ``(point of one, point of other)`` within the sum of their bounds.

    The points of each side are grouped by their largest bound within a factor
    2, and each pair of groups that meet is searched in the cube of the sum of
    their largest bounds, padded against rounding: the caller tests the pairs.
    Only the bounds of the points searched widen a search. Where those cubes
    hold more than :data:`_CROWD` points each, as where a bound along one axis
    is far over the cells along another, they are searched by
    :func:`_within_axes`, as are all points where groups meeting would visit
    each more than :data:`_SPREAD` times, as where bounds grow along two axes
    and the groups, shells about the origin, all meet.
    """
    from scipy.spatial import KDTree

    sides = (
        _groups(coords, bound, one, _exponent(bound[one].max(axis=1))),
        _groups(coords, bound, other, _exponent(bound[other].max(axis=1))),
    )
    meeting = _meeting(*sides)
    visits = sum(len(sides[0][n].points) + len(sides[1][k].points) for n, k in meeting)
    if visits > _SPREAD * (len(one) + len(other)):
        return _within_axes(coords, bound, one, other)
    trees: dict[tuple[int, int], Any] = {}

    def tree(side: int, n: int) -> Any:
        if (side, n) not in trees:
            trees[side, n] = KDTree(coords[sides[side][n].points])
        return trees[side, n]

    found_i, found_j = [], []
    for n, k in meeting:
        g, h = sides[0][n], sides[1][k]
        reach = float((g.reach + h.reach).max()) * (1.0 + 4.0 * _EPS)
        # counted first, not listed
        many = _CROWD * (len(g.points) + len(h.points))
        if tree(0, n).count_neighbors(tree(1, k), reach, p=np.inf) > many:
            i, j = _within_axes(coords, bound, g.points, h.points)
        else:
            found = tree(0, n).sparse_distance_matrix(
                tree(1, k), reach, p=np.inf, output_type="ndarray"
            )
            i, j = g.points[found["i"]], h.points[found["j"]]
        found_i.append(i)
        found_j.append(j)
    if not found_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(found_i), np.concatenate(found_j)


def _within_axes(
    coords: FloatArray, bound: FloatArray, one: IntArray, other: IntArray
) -> tuple[IntArray, IntArray]:
    """Return ``(point of one, point of other)`` within the sum of their bounds.

    The points of each side are grouped by their bound within a factor 2 on
    every axis, and each pair of groups that meet is searched with coordinates
    scaled per axis by a power of two, which is exact, to make the sum of
    their largest bounds a cube: a large bound along one axis widens the
    search along no other.
    """
    from scipy.spatial import KDTree

    ones = _groups(coords, bound, one, _exponent(bound[one]))
    others = _groups(coords, bound, other, _exponent(bound[other]))
    found_i, found_j = [], []
    for n, k in _meeting(ones, others):
        g, h = ones[n], others[k]
        reach = g.reach + h.reach
        # each side in the box where it meets the other
        lo, hi = _outward(
            np.maximum(g.lo, h.lo) - reach, np.minimum(g.hi, h.hi) + reach
        )
        points = g.points[_inside(coords[g.points], lo, hi)]
        targets = h.points[_inside(coords[h.points], lo, hi)]
        if not len(points) or not len(targets):
            continue
        scale = np.where(reach > 0.0, np.ldexp(1.0, -np.frexp(reach)[1]), 1.0)
        cube = float((reach * scale).max()) * (1.0 + 4.0 * _EPS)
        found = KDTree(coords[points] * scale).sparse_distance_matrix(
            KDTree(coords[targets] * scale), cube, p=np.inf, output_type="ndarray"
        )
        found_i.append(points[found["i"]])
        found_j.append(targets[found["j"]])
    if not found_i:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(found_i), np.concatenate(found_j)


def _mutual_nearest(
    a: IntArray, b: IntArray, distance: FloatArray, member: IntArray, count: int
) -> tuple[IntArray, IntArray, FloatArray]:
    """Return the pairs whose points are each the nearest of their member to the other.

    The pairs come each way; ties go to the lower point.
    """
    order = np.lexsort((b, distance, member[b], a))
    a, b, distance = a[order], b[order], distance[order]
    first = np.ones(len(a), dtype=bool)
    first[1:] = (a[1:] != a[:-1]) | (member[b[1:]] != member[b[:-1]])
    a, b, distance = a[first], b[first], distance[first]
    span = np.int64(count)
    mutual = np.isin(a * span + b, b * span + a)
    return a[mutual], b[mutual], distance[mutual]


def _mixed(labels: IntArray, member: IntArray) -> npt.NDArray[np.bool_]:
    """Return which labels are on two points of one member.

    Returns:
        A flag per label, ``True`` where it holds two points of a member.
    """
    span = np.int64(member.max() + 1) if len(member) else np.int64(1)
    pairs = np.unique(labels * span + member)
    held = np.bincount(pairs // span, minlength=len(labels))
    size = np.bincount(labels, minlength=len(labels))
    return held < size


def _greedy(
    a: IntArray, b: IntArray, distance: FloatArray, member: IntArray, count: int
) -> IntArray:
    """Join the pairs nearest first, skipping one that would join two of a member.

    Returns:
        The label of each point.
    """
    held: dict[int, set[int]] = {}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    points = np.unique(np.r_[a, b])  # the others are their own
    parent = dict(zip(points.tolist(), points.tolist(), strict=True))
    for k in np.argsort(distance, kind="stable"):
        ra, rb = root(int(a[k])), root(int(b[k]))
        if ra == rb:
            continue
        ma = held.pop(ra, {int(member[ra])})
        mb = held.pop(rb, {int(member[rb])})
        if ma & mb:
            held[ra], held[rb] = ma, mb
            continue
        parent[rb] = ra
        held[ra] = ma | mb
    labels = np.arange(count, dtype=np.int64)
    labels[points] = [root(i) for i in points.tolist()]
    return labels


def _cell_sources(pieces: Sequence[Piece]) -> tuple[IntArray, IntArray]:
    """Return the member and the source cell of every gathered cell."""
    members, cells = [], []
    for number, piece in enumerate(pieces):
        for _, owners in piece.fe_cells():
            members.append(np.full(len(owners), number, dtype=np.int64))
            cells.append(owners)
    if not members:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(members), np.concatenate(cells)


def _region_of(
    shape: Shape, member_of: IntArray, source_cell: IntArray
) -> tuple[Any, ...]:
    """Return the members a shape is cut from, and its first source cell."""
    if shape.cell_take is None or not len(shape.cell_take):
        return ((), ())
    taken = shape.cell_take
    members = tuple(int(m) for m in np.unique(member_of[taken]))
    order = np.lexsort((source_cell[taken], member_of[taken]))
    first = taken[order[0]]
    return (members, (int(member_of[first]), int(source_cell[first])))


def _joined(
    take: IntArray, by_rep: tuple[IntArray, IntArray]
) -> tuple[IntArray, IntArray]:
    """Return ``(output point, gathered point)`` for every point joined into one.

    *by_rep* is the point each gathered point joins, sorted stably, and the
    gathered points in that order. Pairs run by output point, then gathered
    point, the first zone first.
    """
    return _expand(take, *by_rep)


def _joined_cells(
    take: IntArray, by_kept: tuple[IntArray, IntArray]
) -> tuple[IntArray, IntArray]:
    """Return ``(output cell, gathered cell)``, dropped repeats with their kept cell.

    *by_kept* is the kept cell of each dropped one, sorted stably, and the
    dropped cells in that order. Pairs run by output cell, the cell kept first.
    """
    extra_out, extra_src = _expand(take, *by_kept)
    out = np.r_[np.arange(len(take)), extra_out]
    src = np.r_[take, extra_src]
    rank = np.r_[np.zeros(len(take)), np.ones(len(extra_out))]
    order = np.lexsort((rank, out))
    return out[order].astype(np.int64), src[order].astype(np.int64)


def _expand(
    take: IntArray, keys: IntArray, values: IntArray
) -> tuple[IntArray, IntArray]:
    """Return ``(k, value)`` for every value whose sorted *keys* entry is ``take[k]``."""
    lo = np.searchsorted(keys, take, side="left")
    hi = np.searchsorted(keys, take, side="right")
    count = hi - lo
    out = np.repeat(np.arange(len(take), dtype=np.int64), count)
    within = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    return out, values[np.repeat(lo, count) + within].astype(np.int64)


def _oriented(
    corners: IntArray, owners: IntArray, coords: FloatArray, up: FloatArray
) -> tuple[IntArray, IntArray]:
    """Return the cells of an isosurface as triangles facing the way *up* grows.

    Triangles from cells of an FE zone face that way already, those of an
    ordered piece take it from the edges their points are on.
    """
    triangles, source = _cut.uphill_triangles(corners, coords, up)
    return triangles, owners[source]


def _distinct(
    cells: Sequence[tuple[IntArray, IntArray]],
    member_of: IntArray,
    oriented: bool = False,
) -> tuple[list[tuple[IntArray, IntArray]], tuple[IntArray, IntArray]]:
    """Drop the cells that repeat a cell of another member, the first kept.

    A plane on the face between two zones cuts both, and their slices are the
    same cells once their points are merged. Cells of one member never repeat
    each other: an isosurface's two sheets along a ridge are both kept. With
    *oriented*, cells repeat only running the same way round, so the sheets of
    a ridge on the face between two zones, from a cell of each, are kept too.

    Returns:
        The cells, in their groups, and the gathered ids of the dropped cells
        with those of the cells kept in their place.
    """
    keep = [np.zeros(len(c), dtype=bool) for c, _ in cells]
    dropped, kept = [], []
    widths = {c.shape[1] for c, _ in cells if len(c)}
    for width in widths:
        groups = [n for n, (c, _) in enumerate(cells) if len(c) and c.shape[1] == width]
        keys = np.concatenate([
            _turned(cells[n][0]) if oriented else np.sort(cells[n][0], axis=1)
            for n in groups
        ])
        ids = np.concatenate([cells[n][1] for n in groups])
        _, first, inverse = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        inverse = np.ravel(inverse)
        mask = member_of[ids] == member_of[ids[first[inverse]]]  # first's own kept
        dropped.append(ids[~mask])
        kept.append(ids[first[inverse[~mask]]])
        start = 0
        for n in groups:
            size = len(cells[n][0])
            keep[n] = mask[start : start + size]
            start += size
    out = [(c[k], o[k]) for (c, o), k in zip(cells, keep, strict=True)]
    if not dropped:
        return out, (np.zeros(0, np.int64), np.zeros(0, np.int64))
    return out, (np.concatenate(dropped), np.concatenate(kept))


def _turned(rows: IntArray) -> IntArray:
    """Return each row turned round to start at its least entry, its order kept."""
    start = np.argmin(rows, axis=1)
    columns = (start[:, None] + np.arange(rows.shape[1])) % rows.shape[1]
    return np.take_along_axis(rows, columns, axis=1)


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
    triangles: bool = False,
) -> list[Shape]:
    """Return the surfaces of *cells*: by region, or one.

    An isosurface's cells are *triangles*, facing as they are. Slices run
    counterclockwise about the normal of their last plane.
    """
    if triangles:
        rings = list(cells)
    else:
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
        region = np.ravel(region)
        count = int(region.max()) + 1 if len(region) else 0
        # Each group's cells by region, sorted once, in their order within it
        by_region: list[list[tuple[IntArray, IntArray]]] = [[] for _ in range(count)]
        for (c, o), s in zip(rings, _starts(rings), strict=True):
            labels_here = region[s : s + len(c)]
            order = np.argsort(labels_here, kind="stable")
            bounds = np.searchsorted(labels_here[order], np.arange(count + 1))
            for label in np.flatnonzero(np.diff(bounds)):
                rows = order[bounds[label] : bounds[label + 1]]
                by_region[label].append((c[rows], o[rows]))
        return [_surface(picked, polygons, triangles) for picked in by_region]
    return [_surface(rings, polygons, triangles)]


def _starts(rings: Sequence[tuple[IntArray, IntArray]]) -> list[int]:
    sizes = [len(c) for c, _ in rings]
    return list(np.cumsum([0, *sizes[:-1]]))


def _surface(
    rings: Sequence[tuple[IntArray, IntArray]], polygons: bool, triangles: bool = False
) -> Shape:
    """Return a surface zone of rings: quadrilaterals, polygons or triangles."""
    if polygons:
        return _polygon_shape(rings)
    if triangles:
        used, local = _compact(np.concatenate([c for c, _ in rings]))
        return Shape(
            ZoneType.FETRIANGLE,
            used,
            cell_take=np.concatenate([o for _, o in rings]),
            node_map=local,
        )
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
    differ: set[str],
    gathered: dict[tuple[Any, ...], Any] | None = None,
) -> Zone:
    """Build an output zone, its values interpolated from the members.

    *gathered* keeps the values of all the members' points or cells, for the
    other shapes of the same members: each takes its own from them.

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
            whole = key[0], nodal
            found = None if gathered is None else gathered.get(whole)
            if found is None:
                found = _gather_values(members, variables, nodal, name)
                if gathered is not None:
                    gathered[whole] = found
            values = _values(found, shape, nodal, name, differ)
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
    """Return the normalized state the arrays of *variables* share.

    Raises:
        ValueError: If the arrays are in different states.
    """
    found = {get_state(v._values) for v in variables if v._values is not None}
    if len(found) > 1:
        raise ValueError(
            f"Variable {name!r} is normalized in some zones and not in others, "
            "or by other scales: denormalize() it first."
        )
    return found.pop() if found else None


def _gather_values(
    members: Sequence[Member], variables: Sequence[Any], nodal: bool, name: str
) -> tuple[npt.NDArray[np.float64], set[Any]]:
    """Return the values of one variable at all the members' points or cells.

    Each member is read at its own location. Nodal values of a member whose
    values are cell-centered are the averages of its cells around each node.

    Returns:
        The values, the points or cells of the members one after another, and
        the types of the members' arrays.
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
    return np.concatenate(parts), dtypes


def _values(
    gathered: tuple[npt.NDArray[np.float64], set[Any]],
    shape: Shape,
    nodal: bool,
    name: str,
    differ: set[str],
) -> npt.NDArray[Any]:
    """Return the values of one variable on the points or cells of *shape*.

    A point or cell joined from several takes the first finite value of them,
    and *name* goes to *differ* if their finite values differ.
    """
    values, dtypes = gathered
    take = shape.take if nodal else shape.cell_take
    pairs = shape.point_pairs if nodal else shape.cell_pairs
    assert take is not None
    if pairs is None:
        values = values[take]
    else:
        values, disagree = _first_finite(values, pairs, len(take))
        if disagree:
            differ.add(name)
    if len(dtypes) == 1:
        (dtype,) = dtypes
        if np.issubdtype(dtype, np.floating):
            values = values.astype(dtype)
    return values


def _first_finite(
    values: npt.NDArray[np.float64], pairs: tuple[IntArray, IntArray], count: int
) -> tuple[npt.NDArray[np.float64], bool]:
    """Return the first finite value of each output, and whether any differ.

    Args:
        values: The gathered values.
        pairs: ``(output, gathered)``, by output then priority.
        count: The number of outputs.
    """
    out_index, source = pairs
    picked = values[source]
    finite = np.isfinite(picked)
    out_index, picked = out_index[finite], picked[finite]
    result = np.full(count, np.nan)
    if not len(out_index):
        return result, False
    starts = np.flatnonzero(np.r_[True, out_index[1:] != out_index[:-1]])
    result[out_index[starts]] = picked[starts]
    low = np.minimum.reduceat(picked, starts)
    high = np.maximum.reduceat(picked, starts)
    scale = np.maximum(np.abs(low), np.abs(high))
    return result, bool(np.any(high - low > 1e-6 * scale))


# ======================================================================================
# Probes
# ======================================================================================


def probe_dataset(
    ds: Dataset, points: npt.NDArray[np.float64], zones: Any, strand_id: int | None
) -> Dataset:
    """Return a dataset of the values at *points*, one I-ordered zone per time.

    Each point takes the values of the first zone holding it, in the order of
    *zones*, or of the dataset, by where each strand first comes: the transient
    zones of a time before the static ones. A point in no zone has NaN.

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
    groups = _by_time(ds, picked, picked_order=True)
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
            found, weights, cells, exact = locators[key]
            located.append((zone, found, weights, cells, exact))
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
            # A zone holding a point against its coordinates as stored first,
            # then one holding it only within their rounding, each in order
            for loose in (False, True):
                now = np.zeros(count, dtype=bool)
                for zone, found, weights, cells, exact in located:
                    var = zone._vars[position]
                    if var._values is None:
                        continue
                    any_data = True
                    mask = found & ~exact if loose else exact
                    key = (id(weights), id(var._values))
                    here = memo.get(key)
                    if here is None:
                        flat = np.ravel(var._values, order="F").astype(np.float64)
                        if var._location is ValueLocation.NODAL:
                            here = weights @ flat
                        else:
                            here = np.where(found, flat[np.maximum(cells, 0)], np.nan)
                        memo[key] = here
                    again = mask & now
                    if again.any() and not np.allclose(
                        values[again], here[again], rtol=1e-6, atol=0.0, equal_nan=True
                    ):
                        disagree = True
                    fresh = mask & ~taken
                    values[fresh] = here[fresh]
                    taken |= mask
                    now |= mask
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
        # The values keep the normalized state of the arrays they come from,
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
