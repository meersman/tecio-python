"""Work out what a plot of a dataset or zone shows: zones, variables and labels.

Nothing here imports a plotting library. The result is a spec of arrays and
strings that a backend draws.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from .._constants import ValueLocation, ZoneType
from .._criteria import Criterion
from .._subset import _Keep, _keep, _node_mask
from .._varmeta import LABEL_KEY, UNITS_KEY
from ._cells import cell_blocks
from ._spec import Line, LinePlot

if TYPE_CHECKING:
    from .._dataset import Dataset
    from .._zone import Zone

__all__ = ["Source", "line_plot", "variable_label", "zone_label"]

ZoneSelection = int | str | Sequence[int | str] | Callable[["Zone"], bool] | None
Blank = Criterion | Callable[["Zone"], Any] | None


@dataclass
class Source:
    """What is plotted: the zones, and the dataset that holds the metadata."""

    dataset: Dataset | None
    zones: list[Zone]
    single: bool

    @classmethod
    def of(cls, data: Dataset | Zone) -> Source:
        """Return the source of a dataset or a zone.

        Raises:
            TypeError: If *data* is neither.
        """
        from .._dataset import Dataset
        from .._zone import Zone

        if isinstance(data, Dataset):
            return cls(data, list(data.zones), False)
        if isinstance(data, Zone):
            return cls(data.dataset, [data], True)
        raise TypeError(f"Only a Dataset or a Zone is plotted, got {type(data)}.")

    @property
    def names(self) -> list[str]:
        """Names of the variables, in order."""
        if self.dataset is not None:
            return list(self.dataset.variable_names)
        return [var.name for var in self.zones[0].variables] if self.zones else []

    def grid(self) -> tuple[tuple[str, ...], bool]:
        """Return the grid variables and whether they were set rather than guessed."""
        from .._dataset import _guess_grid

        if self.dataset is not None and self.dataset.grid:
            return self.dataset.grid, True
        return tuple(_guess_grid(self.names)), False

    @property
    def meta(self) -> Dataset | Zone | None:
        """Holder of the labels and units: the dataset, else the zone alone."""
        if self.dataset is not None:
            return self.dataset
        return self.zones[0] if self.zones else None

    @property
    def solution_times(self) -> tuple[float, ...]:
        """Times of the transient zones, those of the dataset for a dataset."""
        if self.dataset is not None and not self.single:
            return self.dataset.solution_times
        return tuple(sorted({z.solution_time for z in self.zones if z.strand_id > 0}))

    @property
    def title(self) -> str:
        """Title of the dataset, empty for a zone alone."""
        return "" if self.dataset is None or self.single else self.dataset.title


def variable_label(meta: Dataset | Zone | None, name: str) -> str:
    """Return the label of variable *name*, with its units if they are not in it.

    The label is the variable auxiliary data ``Label``, else the name. The units
    are ``Units``, added as ``" [units]"`` unless the text holds them in brackets
    or parentheses already, as ``"X [m]"`` does. They are read from the dataset,
    or from a zone that belongs to none, which keeps the auxiliary data of its
    variables.
    """
    from .._dataset import Dataset

    if meta is None:
        return name
    if not isinstance(meta, Dataset) and meta.dataset is not None:
        meta = meta.dataset
    if isinstance(meta, Dataset):
        label, units = meta.labels.get(name), meta.units.get(name)
    else:
        aux = meta._var_aux.get(name) or {}
        label, units = aux.get(LABEL_KEY), aux.get(UNITS_KEY)
    text = label or name
    if units and f"[{units}]" not in text and f"({units})" not in text:
        text = f"{text} [{units}]"
    return text


def zone_label(zone: Zone) -> str:
    """Return the legend entry of *zone*: its label, else its title."""
    return zone.label or zone.title


def _hidden_boundary(zone: Zone) -> bool:
    """Return whether *zone* is a boundary that Tecplot hides, one not a wall."""
    props = zone.reference.property
    return bool(props.get("is_boundary")) and props.get("boundary_condition") != "Wall"


def select_zones(
    source: Source,
    zones: ZoneSelection,
    solution_time: float | str | None,
    strand_id: int | Sequence[int] | None,
    dimension: int | None,
) -> list[Zone]:
    """Return the zones a plot shows.

    Given *zones* are taken as they are, the time and strand still apply if
    given. Otherwise the defaults of Tecplot apply: boundaries other than walls
    are hidden, and zones of another cell dimension than *dimension*.

    Static zones (strand 0) show at every time. A transient zone shows when its
    time is *solution_time*: ``"last"`` (the default without *zones*),
    ``"first"``, or a time of :attr:`Dataset.solution_times`, matched exactly.

    Raises:
        ValueError: If *solution_time* is not a time of the dataset.
    """
    candidates = source.zones
    if source.single:
        chosen = list(candidates)
    elif zones is None:
        chosen = [z for z in candidates if not _hidden_boundary(z)]
        if dimension is not None:
            chosen = [z for z in chosen if _cell_dimension(z) == dimension]
        if solution_time is None:
            solution_time = "last"
    elif callable(zones):
        chosen = [z for z in candidates if zones(z)]
    else:
        assert source.dataset is not None
        # As Dataset.select: a title names every zone of that title
        chosen = [candidates[i] for i in source.dataset._zone_indices(zones)]

    times = list(source.solution_times)
    if solution_time not in (None, "first", "last") and not times:
        raise ValueError(
            f"No zone has the solution time {solution_time!r}, no zone is transient."
        )
    if solution_time is not None and times:
        if solution_time == "last":
            time = times[-1]
        elif solution_time == "first":
            time = times[0]
        elif isinstance(solution_time, str) or float(solution_time) not in times:
            raise ValueError(
                f"No zone has the solution time {solution_time!r}. The times are "
                f"{times}, or use 'first' or 'last'."
            )
        else:
            time = float(solution_time)
        chosen = [z for z in chosen if z.strand_id == 0 or z.solution_time == time]
    if strand_id is not None:
        strands = {strand_id} if isinstance(strand_id, int) else set(strand_id)
        chosen = [z for z in chosen if z.strand_id == 0 or z.strand_id in strands]
    return chosen


def _cell_dimension(zone: Zone) -> int | None:
    """Return the cell dimension of *zone*, ``None`` while it is not known."""
    try:
        return zone.cell_dimension
    except ValueError:
        return None


def _axes_names(
    source: Source, x: str | None, y: str | Sequence[str] | None
) -> tuple[str, list[str], str | None]:
    """Return the x, the y and the z variables of a line plot.

    *x* defaults to the first grid variable, else the first variable. *y*
    defaults to the second grid variable when *x* is the first, else the
    variable after *x*. A grid of three variables, neither *x* nor *y* given,
    makes lines in 3-D through all three.

    Raises:
        ValueError: If there is no variable to plot, or a name is unknown.
    """
    names = source.names
    grid, _ = source.grid()
    if x is None and y is None and len(grid) == 3:
        return grid[0], [grid[1]], grid[2]
    if x is None:
        x = grid[0] if grid else (names[0] if names else None)
    if x is None:
        raise ValueError("There is no variable to plot.")
    if y is None:
        if len(grid) > 1 and x == grid[0]:
            ys = [grid[1]]
        else:
            after = (
                [n for n in names[names.index(x) + 1 :] if n != x] if x in names else []
            )
            if not after:
                raise ValueError(f"There is no variable after {x!r} to plot, name y.")
            ys = [after[0]]
    else:
        ys = [y] if isinstance(y, str) else list(y)
    unknown = [n for n in (x, *ys) if n not in names]
    if unknown:
        raise ValueError(f"Unknown variables {unknown}, the variables are {names}.")
    return x, ys, None


def _values(zone: Zone, name: str) -> tuple[npt.NDArray[Any] | None, ValueLocation]:
    """Return the values of *name* in *zone* as floats, ``None`` if passive."""
    variable = zone.variables[name]
    values = zone.get_array(name)
    if values is None:
        return None, variable.value_location
    return np.asarray(values, dtype=float).ravel(order="F"), variable.value_location


def blanking(zone: Zone, blank: Blank) -> _Keep | None:
    """Return where *blank* is true in *zone*, evaluated once, ``None`` without it.

    The result gives the hidden nodes or cells as asked, converting only when
    needed and once: a cell is hidden when *blank* is true at any of its nodes.
    """
    return None if blank is None else _keep(zone, blank, "any")


def hidden_cells(blanked: _Keep | None) -> npt.NDArray[np.bool_] | None:
    """Return the hidden cells, in storage order, ``None`` without blanking."""
    if blanked is None:
        return None
    hidden = blanked.full(ValueLocation.CELL_CENTERED)
    # Ordered zones give the natural shape, cells are stored in Fortran order
    return np.asarray(hidden, dtype=bool).ravel(order="F")


def hidden_nodes(zone: Zone, hidden: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Return the nodes of no shown cell, in storage order."""
    shown = (~hidden).reshape(zone.cell_shape, order="F")
    return ~np.asarray(_node_mask(zone, shown)).ravel(order="F")


def _blanked(
    values: npt.NDArray[Any],
    at: ValueLocation,
    cells: npt.NDArray[np.bool_] | None,
    nodes: npt.NDArray[np.bool_] | None,
) -> npt.NDArray[Any]:
    """Return *values* with NaN at the hidden *cells* or *nodes*, as at *at*."""
    hidden = cells if at is ValueLocation.CELL_CENTERED else nodes
    if hidden is None or not hidden.any():
        return values
    return np.where(hidden, np.nan, values)


def _sample_mask(
    zone: Zone, blanked: _Keep | None, at: ValueLocation
) -> npt.NDArray[np.bool_] | None:
    """Return the points at *at* that are blanked, in storage order.

    A nodal blank hides the cells of any node it is true at.

    Raises:
        ValueError: If the blank is cell-centered and the points are nodes.
    """
    if blanked is None:
        return None
    keep = blanked
    if at is ValueLocation.NODAL and not keep.given(at):
        raise ValueError(
            f"A cell-centered blank has no value at the nodes of zone "
            f"{zone.title!r}, which are sorted or grouped. Blank by nodal "
            "variables, or plot cell-centered values."
        )
    return np.asarray(keep.full(at), dtype=bool).ravel(order="F")


def _segments(
    zone: Zone, values: npt.NDArray[Any], cells: npt.NDArray[np.bool_] | None
) -> npt.NDArray[Any]:
    """Return nodal *values* at the shown cells of a FE line zone, broken by NaN."""
    pieces = []
    for corners, owner in cell_blocks(zone):
        if cells is not None:
            corners = corners[~cells[owner]]
        gap = np.full((len(corners), 1), np.nan)
        pieces.append(np.hstack([values[corners], gap]).ravel())
    return np.concatenate(pieces) if pieces else np.zeros(0)


def _broken(
    values: npt.NDArray[Any],
    cells: npt.NDArray[np.bool_] | None,
    nodes: npt.NDArray[np.bool_] | None,
) -> npt.NDArray[Any]:
    """Return nodal *values* of an ordered line, broken at each hidden cell.

    A NaN goes between the ends of a hidden cell whose ends both show. Where
    follows from the hidden *cells* and *nodes* alone, so each coordinate breaks
    at the same places and they keep one length.
    """
    if cells is None or nodes is None:
        return values
    gaps = np.flatnonzero(cells & ~nodes[:-1] & ~nodes[1:]) + 1
    return np.insert(values, gaps, np.nan) if len(gaps) else values


def line_plot(
    source: Source,
    *,
    x: str | None,
    y: str | Sequence[str] | None,
    zones: ZoneSelection,
    solution_time: float | str | None,
    strand_id: int | Sequence[int] | None,
    sort_by: str | None,
    group_by: str | None,
    blank: Blank,
    secondary_y: str | Sequence[str] | None,
    subplots: bool,
) -> LinePlot:
    """Return the lines of a line plot of *source*.

    Raises:
        ValueError: If a variable is unknown, a zone is not of lines, values of a
            line are at different locations, or there is nothing to plot.
    """
    xname, ynames, zname = _axes_names(source, x, y)
    secondary = (
        set()
        if secondary_y is None
        else {secondary_y}
        if isinstance(secondary_y, str)
        else set(secondary_y)
    )
    unknown = secondary - set(ynames)
    if unknown:
        raise ValueError(f"secondary_y names {sorted(unknown)}, which are not in y.")
    if zname is not None and (secondary or subplots):
        raise ValueError(
            "Lines in 3-D have no second y axis or subplots, name x and y for a "
            "plot in 2-D."
        )
    for name in (sort_by, group_by):
        if name is not None and name not in source.names:
            raise ValueError(f"Unknown variable {name!r}.")

    chosen = select_zones(source, zones, solution_time, strand_id, dimension=1)
    for zone in chosen:
        if _cell_dimension(zone) != 1:
            raise ValueError(
                f"Zone {zone.title!r} is not a line zone, a line plot shows I-ordered "
                "and FELINESEG zones."
            )
    meta = source.meta
    lines: list[Line] = []
    plotted: list[str] = []
    follows_cells = sort_by is None and group_by is None
    for zone in chosen:
        blanked = blanking(zone, blank)  # once per zone, for every curve
        cells = nodes = None
        if follows_cells or zone.zone_type is not ZoneType.ORDERED:
            # Lines along the cells: blank by the hidden cells
            cells = hidden_cells(blanked)
            nodes = None if cells is None else hidden_nodes(zone, cells)
        drawn = False
        for index, yname in enumerate(ynames):
            names = [xname, yname] if zname is None else [xname, yname, zname]
            found = [_values(zone, name) for name in names]
            if any(values is None for values, _ in found):
                continue
            at = found[0][1]
            for name, (_, where) in zip(names, found, strict=True):
                if where is not at:
                    raise ValueError(
                        f"In zone {zone.title!r}, {xname!r} is {at.name.lower()} "
                        f"and {name!r} is {where.name.lower()}. Make one at the "
                        "other location first, with zone[name].as_nodal()."
                    )
            coords = [values for values, _ in found if values is not None]
            hidden = (cells, nodes)
            for parts, group in _parts(
                zone, coords, at, sort_by, group_by, meta, hidden, blanked
            ):
                lines.append(
                    Line(
                        parts[0],
                        parts[1],
                        z=parts[2] if len(parts) > 2 else None,
                        label=_line_label(zone, yname, group, meta),
                        panel=index if subplots else 0,
                        secondary=yname in secondary,
                    )
                )
                drawn = True
        if drawn:
            plotted.append(zone_label(zone))
    if not lines:
        raise ValueError(
            "There is nothing to plot: no line zone holds these variables."
        )

    _finish_labels(lines, plotted, ynames, subplots, group_by is not None)
    panels = len(ynames) if subplots else 1
    ylabels = []
    for panel in range(panels):
        names = [ynames[panel]] if subplots else ynames
        left = [variable_label(meta, n) for n in names if n not in secondary]
        right = [variable_label(meta, n) for n in names if n in secondary]
        ylabels.append((", ".join(left), ", ".join(right)))
    grid, explicit = source.grid()
    axes = {xname, *ynames} | ({zname} if zname else set())
    return LinePlot(
        lines,
        xlabel=variable_label(meta, xname),
        ylabels=ylabels,
        zlabel=None if zname is None else variable_label(meta, zname),
        title=source.title,
        equal_aspect=explicit and len(ynames) == 1 and axes <= set(grid),
        zones=plotted,
    )


def _parts(
    zone: Zone,
    coords: list[npt.NDArray[Any]],
    at: ValueLocation,
    sort_by: str | None,
    group_by: str | None,
    meta: Dataset | Zone | None,
    hidden: tuple[npt.NDArray[np.bool_] | None, npt.NDArray[np.bool_] | None],
    blanked: _Keep | None,
) -> list[tuple[list[npt.NDArray[Any]], str]]:
    """Return the lines of one y of a zone: by group, points in order.

    *hidden* are the cells and the nodes blanked. In the order of the zone a
    hidden cell breaks the line even where its ends show. Sorted or grouped, the
    points are no longer joined by the cells, *blanked* hides the points it is
    true at.

    Raises:
        ValueError: If a FE line zone is sorted or grouped, the variable sorted
            or grouped by is at another location, or a cell-centered blank
            would hide nodal points that are sorted or grouped.
    """
    cells, nodes = hidden
    if zone.zone_type is not ZoneType.ORDERED:
        if sort_by or group_by:
            raise ValueError(
                f"FE line zone {zone.title!r} is drawn by its cells, it is not "
                "sorted or grouped."
            )
        if at is ValueLocation.CELL_CENTERED:
            return [([_blanked(v, at, cells, nodes) for v in coords], "")]
        return [([_segments(zone, v, cells) for v in coords], "")]
    if sort_by is None and group_by is None:
        coords = [_blanked(values, at, cells, nodes) for values in coords]
        if at is ValueLocation.NODAL:
            coords = [_broken(values, cells, nodes) for values in coords]
        return [(coords, "")]
    # Sorted or grouped, the order of storage joins no points: blank the points
    hidden_points = _sample_mask(zone, blanked, at)
    if hidden_points is not None:
        coords = [np.where(hidden_points, np.nan, values) for values in coords]
    keys = {}
    for name in (sort_by, group_by):
        if name is not None:
            values, where = _values(zone, name)
            if values is None:
                return []
            if where is not at:
                raise ValueError(
                    f"In zone {zone.title!r}, {name!r} is {where.name.lower()} and "
                    f"the plotted values are {at.name.lower()}."
                )
            keys[name] = values
    groups: list[tuple[npt.NDArray[np.int64], str]] = [(np.arange(len(coords[0])), "")]
    if group_by is not None:
        groups = _groups(keys[group_by], variable_label(meta, group_by))
    parts = []
    for index, text in groups:
        if sort_by is not None:
            index = index[np.argsort(keys[sort_by][index], kind="stable")]
        parts.append(([values[index] for values in coords], text))
    return parts


# Above this many groups a line plot warns, a legend of them is no use
MANY_GROUPS = 100


def _groups(
    values: npt.NDArray[Any], label: str
) -> list[tuple[npt.NDArray[np.int64], str]]:
    """Return the points of each distinct value of *values*, in their order.

    One sort splits them, so the cost follows the points, not points by groups.
    """
    finite = np.flatnonzero(~np.isnan(values))
    if not len(finite):
        return []  # no group in this zone
    distinct, inverse = np.unique(values[finite], return_inverse=True)
    if len(distinct) > MANY_GROUPS:
        warnings.warn(
            f"group_by {label!r} makes {len(distinct)} lines, one per value.",
            stacklevel=5,
        )
    order = finite[np.argsort(inverse, kind="stable")]
    pieces = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    return [
        (piece, f"{label} = {value:g}")
        for piece, value in zip(pieces, distinct, strict=True)
    ]


def _line_label(zone: Zone, yname: str, group: str, meta: Dataset | Zone | None) -> str:
    """Return the pieces of a legend entry, joined later as the plot needs them."""
    return "\x00".join((zone_label(zone), variable_label(meta, yname), group))


def _finish_labels(
    lines: list[Line],
    zones: list[str],
    ynames: list[str],
    subplots: bool,
    grouped: bool,
) -> None:
    """Make the legend entries: the zone, the y variable and the group, as needed.

    The zone is named when several zones are plotted, the variable when several
    share a panel, and the group when grouped. A single line is named by its zone.
    """
    many_zones = len(zones) > 1
    many_ys = len(ynames) > 1 and not subplots
    for line in lines:
        zone, variable, group = line.label.split("\x00")
        parts = [
            part
            for part, wanted in (
                (zone, many_zones),
                (variable, many_ys),
                (group, grouped),
            )
            if wanted and part
        ]
        line.label = ", ".join(parts) or zone
