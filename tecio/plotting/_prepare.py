"""Work out what a plot of a dataset or zone shows: zones, variables and labels.

Nothing here imports a plotting library. The result is a spec of arrays and
strings that a backend draws.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from .._constants import ValueLocation, ZoneType
from .._criteria import Criterion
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
    def title(self) -> str:
        """Title of the dataset, empty for a zone alone."""
        return "" if self.dataset is None or self.single else self.dataset.title


def variable_label(dataset: Dataset | None, name: str) -> str:
    """Return the label of variable *name*, with its units if they are not in it.

    The label is the variable auxiliary data ``Label``, else the name. The units
    are ``Units``, added as ``" [units]"`` unless the text holds them in brackets
    or parentheses already, as ``"X [m]"`` does.
    """
    if dataset is None:
        return name
    text = dataset.labels.get(name) or name
    units = dataset.units.get(name)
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
        keys = [zones] if isinstance(zones, (int, str)) else list(zones)
        chosen = [source.dataset.zones[key] for key in keys]

    times = sorted({z.solution_time for z in candidates if z.strand_id > 0})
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


def _blanked(zone: Zone, blank: Blank) -> Zone:
    """Return *zone* with NaN where *blank* is true."""
    if blank is None:
        return zone
    if isinstance(blank, Criterion):
        return zone.where(~blank)
    return zone.where(lambda z: ~np.asarray(blank(z), dtype=bool))


def _segments(zone: Zone, values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return *values* at the cells of a FELINESEG zone, one line broken by NaN."""
    node_map = np.asarray(zone.node_map)
    gap = np.full((len(node_map), 1), np.nan)
    return np.hstack([values[node_map], gap]).ravel()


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
    ds = source.dataset
    lines: list[Line] = []
    plotted: list[str] = []
    for zone in chosen:
        shown = _blanked(zone, blank)
        drawn = False
        for index, yname in enumerate(ynames):
            names = [xname, yname] if zname is None else [xname, yname, zname]
            found = [_values(shown, name) for name in names]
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
            # Keys from the zone before blanking, so blanked points stay in place
            for parts, group in _parts(zone, coords, at, sort_by, group_by, ds):
                lines.append(
                    Line(
                        parts[0],
                        parts[1],
                        z=parts[2] if len(parts) > 2 else None,
                        label=_line_label(zone, yname, group, ds),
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
        left = [variable_label(ds, n) for n in names if n not in secondary]
        right = [variable_label(ds, n) for n in names if n in secondary]
        ylabels.append((", ".join(left), ", ".join(right)))
    grid, explicit = source.grid()
    axes = {xname, *ynames} | ({zname} if zname else set())
    return LinePlot(
        lines,
        xlabel=variable_label(ds, xname),
        ylabels=ylabels,
        zlabel=None if zname is None else variable_label(ds, zname),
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
    ds: Dataset | None,
) -> list[tuple[list[npt.NDArray[Any]], str]]:
    """Return the lines of one y of a zone: by group, points in order.

    The sort and group keys are read from *zone*, *coords* may be blanked.

    Raises:
        ValueError: If a FELINESEG zone is sorted or grouped, or the variable
            sorted or grouped by is at another location.
    """
    if zone.zone_type is not ZoneType.ORDERED:
        if sort_by or group_by:
            raise ValueError(
                f"FELINESEG zone {zone.title!r} is drawn by its cells, it is not "
                "sorted or grouped."
            )
        if at is ValueLocation.CELL_CENTERED:
            return [(coords, "")]
        return [([_segments(zone, values) for values in coords], "")]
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
    count = len(coords[0])
    groups: list[tuple[npt.NDArray[np.bool_], str]] = [(np.ones(count, bool), "")]
    if group_by is not None:
        values = keys[group_by]
        label = variable_label(ds, group_by) if ds is not None else group_by
        groups = [
            (values == value, f"{label} = {value:g}")
            for value in np.unique(values[~np.isnan(values)])
        ]
    parts = []
    for selected, text in groups:
        picked = [values[selected] for values in coords]
        if sort_by is not None:
            order = np.argsort(keys[sort_by][selected], kind="stable")
            picked = [values[order] for values in picked]
        parts.append((picked, text))
    return parts


def _line_label(zone: Zone, yname: str, group: str, ds: Dataset | None) -> str:
    """Return the pieces of a legend entry, joined later as the plot needs them."""
    return "\x00".join((zone_label(zone), variable_label(ds, yname), group))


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
