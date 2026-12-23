"""``Dataset.plot`` and ``Zone.plot``: plots made from the metadata of a dataset."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._backends import get_backend
from ._fields import field_plot
from ._prepare import (
    Blank,
    Source,
    ZoneSelection,
    _cell_dimension,
    line_plot,
    select_zones,
)

if TYPE_CHECKING:
    from .._dataset import Dataset
    from .._zone import Zone

__all__ = ["PlotAccessor", "plot"]


class PlotAccessor:
    """Plots of a dataset or a zone, as ``ds.plot`` and ``zone.plot``.

    Call it to pick the plot from the data, ``ds.plot()`` or ``ds.plot("p")``,
    or use the method of a kind of plot: :meth:`line`, :meth:`contour`,
    :meth:`mesh` or :meth:`surface`. Each returns what the backend draws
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

        * Only line zones (I-ordered and FELINESEG): a :meth:`line` plot. With a
          grid of one variable, *variable* is plotted against it.
        * Otherwise, with *variable*: a :meth:`contour` plot of it.
        * Otherwise a :meth:`mesh` plot in 2-D, a :meth:`surface` plot in 3-D.

        Args:
            variable: The variable to plot.
            kind: ``"line"``, ``"contour"``, ``"mesh"`` or ``"surface"``. Picked
                from the zones by default.
            **kwargs: Passed to the method of the kind.

        Returns:
            The axes drawn into.

        Raises:
            ValueError: If *kind* is unknown.
        """
        source = Source.of(self._data)
        grid, _ = source.grid()
        if kind is None:
            shown = select_zones(
                source,
                kwargs.get("zones"),
                kwargs.get("solution_time"),
                kwargs.get("strand_id"),
                dimension=None,
            )
            lines = bool(shown) and all(_cell_dimension(z) == 1 for z in shown)
            if lines and (variable is None or len(grid) < 2):
                kind = "line"
            elif variable is not None:
                kind = "contour"
            else:
                kind = "surface" if len(grid) == 3 else "mesh"
        if kind == "line":
            if variable is not None:
                kwargs.setdefault("y", variable)
            return self.line(**kwargs)
        if kind == "contour":
            return self.contour(variable, **kwargs)
        if kind in ("mesh", "surface"):
            if variable is not None:
                raise ValueError(f"A {kind} plot shows no variable, got {variable!r}.")
            return getattr(self, kind)(**kwargs)
        raise ValueError(
            f"Unknown kind of plot {kind!r}, use 'line', 'contour', 'mesh' or "
            "'surface'."
        )

    def contour(
        self,
        variable: str | None,
        *,
        zones: ZoneSelection = None,
        solution_time: float | str | None = None,
        strand_id: int | Sequence[int] | None = None,
        blank: Blank = None,
        levels: int | Sequence[float] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap: Any = None,
        colorbar: Any = None,
        ax: Any = None,
        backend: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Color the zones by *variable*, with one color range and one color bar.

        In 2-D, surface zones get filled contours of nodal values and flat cells
        of cell-centered ones; an ordered zone is drawn on its structured grid.
        In 3-D, surfaces are colored cell by cell, a nodal value by the mean of
        the cell's nodes. Line zones are colored segment by segment. Zones where
        the variable is passive show their mesh.

        Which zones show is as for :meth:`line`, and volume zones are hidden
        while a surface or line zone shows, as in Tecplot. Only volume zones show
        their outer faces. To plot two variables with two color bars, call twice
        with the same *ax* and different *zones*.

        Args:
            variable: The variable that colors the zones.
            zones: Zones to plot, see :meth:`line`.
            solution_time: Time of the transient zones, see :meth:`line`.
            strand_id: Strand or strands of the transient zones.
            blank: Hide the cells where this :class:`~tecio.Criterion` is true, at
                any node of the cell for a nodal criterion.
            levels: Number of color bands, 20 by default, or their boundaries.
            vmin: Low end of the colors, the least value by default.
            vmax: High end of the colors, the largest value by default.
            cmap: Colormap, matplotlib's default by default.
            colorbar: Add a color bar labeled with the variable, by default yes.
                Axes, or a list of them, put one color bar beside them all,
                shared by plots with the same *levels*, *vmin* and *vmax*.
            ax: Axes to draw into, 3-D for a grid of 3 variables. New by default.
            backend: Plotting backend, see :func:`tecio.plotting.set_backend`.
            **kwargs: Passed to the matplotlib artists, such as ``alpha``.

        Returns:
            The axes.

        Raises:
            ValueError: If the grid has fewer than 2 variables, the variable is
                unknown, or there is nothing to plot.

        Example:
            >>> ax = ds.plot.contour("p", zones=walls, cmap="viridis")
            >>> ds.plot.contour("Mach", zones=["slice"], cmap="magma", ax=ax)
        """
        spec = field_plot(
            Source.of(self._data),
            "contour",
            variable,
            zones=zones,
            solution_time=solution_time,
            strand_id=strand_id,
            blank=blank,
            levels=levels,
            vmin=vmin,
            vmax=vmax,
        )
        return get_backend(backend).draw_field(
            spec, ax=ax, colorbar=colorbar, cmap=cmap, **kwargs
        )

    def mesh(
        self,
        *,
        zones: ZoneSelection = None,
        solution_time: float | str | None = None,
        strand_id: int | Sequence[int] | None = None,
        blank: Blank = None,
        ax: Any = None,
        backend: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Draw the edges of the cells of the zones, black and thin by default.

        Draw it over a contour plot with the same *ax*. Zones show as for
        :meth:`contour`, volume zones by their outer faces.

        Args:
            zones: Zones to plot, see :meth:`line`.
            solution_time: Time of the transient zones, see :meth:`line`.
            strand_id: Strand or strands of the transient zones.
            blank: Hide the cells where this :class:`~tecio.Criterion` is true.
            ax: Axes to draw into. New by default.
            backend: Plotting backend, see :func:`tecio.plotting.set_backend`.
            **kwargs: Passed to the lines, such as ``color`` and ``linewidth``.

        Returns:
            The axes.

        Example:
            >>> ax = ds.plot.contour("p")
            >>> ds.plot.mesh(ax=ax, color="0.3", linewidth=0.2)
        """
        return self._field(
            "mesh", zones, solution_time, strand_id, blank, ax, backend, kwargs
        )

    def surface(
        self,
        *,
        zones: ZoneSelection = None,
        solution_time: float | str | None = None,
        strand_id: int | Sequence[int] | None = None,
        blank: Blank = None,
        ax: Any = None,
        backend: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Fill the cells of the zones with one color, shaded in 3-D.

        Zones show as for :meth:`contour`, volume zones by their outer faces.

        Args:
            zones: Zones to plot, see :meth:`line`.
            solution_time: Time of the transient zones, see :meth:`line`.
            strand_id: Strand or strands of the transient zones.
            blank: Hide the cells where this :class:`~tecio.Criterion` is true.
            ax: Axes to draw into, 3-D for a grid of 3 variables. New by default.
            backend: Plotting backend, see :func:`tecio.plotting.set_backend`.
            **kwargs: Passed to the matplotlib artists, such as ``facecolor``,
                light gray by default, or ``alpha``.

        Returns:
            The axes.
        """
        return self._field(
            "surface", zones, solution_time, strand_id, blank, ax, backend, kwargs
        )

    def _field(
        self,
        kind: str,
        zones: ZoneSelection,
        solution_time: float | str | None,
        strand_id: int | Sequence[int] | None,
        blank: Blank,
        ax: Any,
        backend: str | None,
        kwargs: dict[str, Any],
    ) -> Any:
        spec = field_plot(
            Source.of(self._data),
            kind,
            None,
            zones=zones,
            solution_time=solution_time,
            strand_id=strand_id,
            blank=blank,
            levels=None,
            vmin=None,
            vmax=None,
        )
        return get_backend(backend).draw_field(spec, ax=ax, **kwargs)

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


def plot(data: Dataset | Zone, *args: Any, **kwargs: Any) -> Any:
    """Plot a dataset or a zone, the same as ``data.plot(...)``.

    See :class:`~tecio.plotting.PlotAccessor`.

    Returns:
        The axes drawn into.

    Example:
        >>> ax = tecio.plot(ds)
    """
    return PlotAccessor(data)(*args, **kwargs)
