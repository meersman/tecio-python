"""``Dataset.plot`` and ``Zone.plot``: plots made from the metadata of a dataset."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._backends import get_backend
from ._prepare import Blank, Source, ZoneSelection, line_plot, select_zones

if TYPE_CHECKING:
    from .._dataset import Dataset
    from .._zone import Zone

__all__ = ["PlotAccessor", "plot"]


class PlotAccessor:
    """Plots of a dataset or a zone, as ``ds.plot`` and ``zone.plot``.

    Call it to pick the plot from the data, ``ds.plot()``, or use the method of
    a kind of plot, ``ds.plot.line(...)``. Each returns what the backend draws
    into, matplotlib :class:`~matplotlib.axes.Axes` by default, to change further.

    What the dataset knows sets up the plot:

    * The grid variables, :attr:`Dataset.grid <tecio.Dataset.grid>` or guessed
      from the names, give the axes.
    * All zones go on one plot. Boundary zones other than walls are hidden, as in
      Tecplot, and of transient data the last solution time shows.
    * Axis labels are :attr:`Dataset.labels <tecio.Dataset.labels>`, else the
      names, with :attr:`Dataset.units <tecio.Dataset.units>`. Legend entries
      are :attr:`Zone.label <tecio.Zone.label>`, else the titles.
    """

    def __init__(self, data: Dataset | Zone) -> None:
        self._data = data

    def __call__(
        self,
        variable: str | None = None,
        *,
        kind: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot the data, picking the kind of plot from the zones.

        Line zones (I-ordered and FELINESEG) make a :meth:`line` plot. With a
        grid of one variable, *variable* is plotted against it.

        Args:
            variable: The variable to plot.
            kind: The kind of plot, ``"line"``. Picked from the zones by default.
            **kwargs: Passed to the method of the kind.

        Returns:
            The axes drawn into.

        Raises:
            ValueError: If *kind* is unknown.
            NotImplementedError: For zones of surface or volume cells, which come
                in a later release.
        """
        source = Source.of(self._data)
        if kind is None:
            shown = select_zones(
                source,
                kwargs.get("zones"),
                kwargs.get("solution_time"),
                kwargs.get("strand_id"),
                dimension=None,
            )
            if shown and all(_dimension(z) == 1 for z in shown):
                kind = "line"
            else:
                raise NotImplementedError(
                    "Only line plots are made so far, of I-ordered and FELINESEG "
                    "zones. Pick them with zones=."
                )
        if kind != "line":
            raise ValueError(f"Unknown kind of plot {kind!r}, use 'line'.")
        if variable is not None:
            grid, _ = source.grid()
            if len(grid) > 1:
                raise NotImplementedError(
                    "Coloring lines by a variable comes with contour plots. Use "
                    f"plot.line(y={variable!r}) to plot it against x."
                )
            kwargs.setdefault("y", variable)
        return self.line(**kwargs)

    def line(
        self,
        x: str | None = None,
        y: str | Sequence[str] | None = None,
        *,
        zones: ZoneSelection = None,
        solution_time: float | str | None = None,
        strand_id: int | Sequence[int] | None = None,
        sort_by: str | None = None,
        group_by: str | None = None,
        blank: Blank = None,
        secondary_y: str | Sequence[str] | None = None,
        subplots: bool = False,
        ax: Any = None,
        legend: bool | None = None,
        backend: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot *y* against *x* for every line zone, one line per zone and *y*.

        Args:
            x: Variable of the x axis. Defaults to the first grid variable, else
                the first variable.
            y: Variable or variables of the y axis. Defaults to the second grid
                variable when *x* is the first, else the variable after *x*.
                Several share the axis, their labels joined, unless *subplots*.
            zones: Zones to plot, 0-based indices or titles, or a function of a
                zone that returns whether to plot it. By default the line zones,
                without boundaries other than walls.
            solution_time: Time of the transient zones to plot: ``"last"``,
                ``"first"`` or one of :attr:`Dataset.solution_times
                <tecio.Dataset.solution_times>`. Static zones show at every time.
                Defaults to ``"last"``, or to all times for given *zones*.
            strand_id: Strand or strands of the transient zones to plot.
            sort_by: Join the points in the order of this variable instead of as
                stored, for example back pressure for a compressor's cane curve.
            group_by: Draw one line for each value of this variable, labeled
                ``"name = value"``, for example the speed lines of a map.
            blank: Leave out the points where this :class:`~tecio.Criterion` is
                true, breaking the line there. Also a function of a zone that
                returns a boolean array.
            secondary_y: Variables of *y* to put on a second y axis on the right.
            subplots: One panel per variable of *y*, sharing the x axis.
            ax: Axes to draw into, one per panel. New ones by default. An axis
                label already there is extended with the new labels.
            legend: Show the legend. By default when there is more than one line.
                Entries name the zone when there are several, the variable when
                several share a panel, and the group, as ``"zone, variable"``.
            backend: Plotting backend, see :func:`tecio.plotting.set_backend`.
            **kwargs: Passed to the backend for every line, such as ``color``,
                ``linestyle`` or ``marker`` of :meth:`matplotlib.axes.Axes.plot`.

        Returns:
            The axes, a NumPy array of them with *subplots* of several *y*.

        Raises:
            ValueError: If a variable is unknown, a given zone is not a line zone,
                *solution_time* is not a time of the dataset, or there is nothing
                to plot.

        Example:
            >>> ax = ds.plot.line(x="mdot", y=["OPR", "TPR"], secondary_y="TPR")
            >>> ds.plot.line(x="mdot", y="OPR", sort_by="p_back", group_by="N")
        """
        spec = line_plot(
            Source.of(self._data),
            x=x,
            y=y,
            zones=zones,
            solution_time=solution_time,
            strand_id=strand_id,
            sort_by=sort_by,
            group_by=group_by,
            blank=blank,
            secondary_y=secondary_y,
            subplots=subplots,
        )
        return get_backend(backend).draw_lines(spec, ax=ax, legend=legend, **kwargs)


def _dimension(zone: Zone) -> int | None:
    try:
        return zone.cell_dimension
    except ValueError:
        return None


def plot(data: Dataset | Zone, *args: Any, **kwargs: Any) -> Any:
    """Plot a dataset or a zone, the same as ``data.plot(...)``.

    See :class:`~tecio.plotting.PlotAccessor`.

    Returns:
        The axes drawn into.

    Example:
        >>> ax = tecio.plot(ds)
    """
    return PlotAccessor(data)(*args, **kwargs)
