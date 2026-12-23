"""Work out a contour, mesh or surface plot: the cells of each zone to draw.

Nothing here imports a plotting library.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .._constants import ValueLocation, ZoneType
from ._cells import (
    Blocks,
    block_edges,
    cell_blocks,
    outer_faces,
    polygon_edges,
)
from ._prepare import (
    Blank,
    Source,
    ZoneSelection,
    _cell_dimension,
    _values,
    blanking,
    hidden_cells,
    select_zones,
    variable_label,
    zone_label,
)
from ._spec import FieldPlot, Patch

if TYPE_CHECKING:
    from .._zone import Zone

__all__ = ["field_plot", "field_zones"]


def field_zones(
    source: Source,
    zones: ZoneSelection,
    solution_time: float | str | None,
    strand_id: int | Sequence[int] | None,
) -> list[Zone]:
    """Return the zones of a field plot.

    Without given *zones*, volume zones are hidden while a surface or line zone
    shows, as in Tecplot, and only their outer faces show otherwise.
    """
    chosen = select_zones(source, zones, solution_time, strand_id, dimension=None)
    if zones is None and not source.single:
        thin = [z for z in chosen if (_cell_dimension(z) or 0) < 3]
        if thin:
            chosen = thin
    return chosen


def _points(zone: Zone, grid: Sequence[str]) -> npt.NDArray[np.floating] | None:
    """Return the nodal coordinates of *zone*, ``(n, d)``, ``None`` if one is missing.

    Raises:
        ValueError: If a grid variable is cell-centered.
    """
    columns = []
    for name in grid:
        values, at = _values(zone, name)
        if values is None:
            return None
        if at is not ValueLocation.NODAL:
            raise ValueError(
                f"The grid variable {name!r} is cell-centered in zone {zone.title!r}."
            )
        columns.append(values)
    return np.column_stack(columns)


def _without(blocks: Blocks, hidden: npt.NDArray[np.bool_] | None) -> Blocks:
    """Return *blocks* without the polygons of *hidden* cells."""
    if hidden is None:
        return blocks
    out = []
    for corners, cells in blocks:
        kept = ~hidden[cells]
        if kept.any():
            out.append((corners[kept], cells[kept]))
    return out


def _patch(
    zone: Zone,
    kind: str,
    grid: Sequence[str],
    variable: str | None,
    blank: Blank,
) -> Patch | None:
    """Return the cells of *zone* to draw, ``None`` without coordinates.

    Raises:
        ValueError: If the zone is a volume in a grid of fewer than 3 axes.
    """
    points = _points(zone, grid)
    if points is None:
        return None
    dimension = _cell_dimension(zone) or 0
    if dimension == 3 and len(grid) < 3:
        raise ValueError(
            f"Volume zone {zone.title!r} needs a grid of 3 variables to be drawn."
        )
    hidden = hidden_cells(blanking(zone, blank))
    polygonal = zone.zone_type is ZoneType.FEPOLYGON
    blocks = _without(
        outer_faces(zone) if dimension == 3 else cell_blocks(zone), hidden
    )
    patch = Patch(zone_label(zone), points, blocks, np.zeros((0, 2), np.int64))

    def with_edges() -> Patch:
        patch.edges = (
            polygon_edges(zone, None if hidden is None else ~hidden)
            if polygonal
            else block_edges(blocks)
        )
        return patch

    if kind == "mesh":
        return with_edges()
    if variable is None:
        return patch

    # Hidden cells are left out of the blocks, so the values need no blanking
    values, at = _values(zone, variable)
    if values is None:
        return with_edges()  # passive: drawn as a mesh
    patch.nodal = at is ValueLocation.NODAL
    patch.values = values
    if (
        zone.zone_type is ZoneType.ORDERED
        and dimension == 2
        and len(grid) == 2
        and hidden is None
    ):
        patch.grid = tuple(
            np.asarray(zone.get_array(name), dtype=float) for name in grid
        )
        natural = zone.get_array(variable)
        patch.grid_values = np.asarray(natural, dtype=float)
    return patch


def field_plot(
    source: Source,
    kind: str,
    variable: str | None,
    *,
    zones: ZoneSelection,
    solution_time: float | str | None,
    strand_id: int | Sequence[int] | None,
    blank: Blank,
    levels: int | Sequence[float] | None,
    vmin: float | None,
    vmax: float | None,
) -> FieldPlot:
    """Return the cells to draw of the zones of *source*.

    Raises:
        ValueError: If the grid has fewer than 2 variables, *variable* is unknown,
            or there is nothing to plot.
    """
    grid, _ = source.grid()
    if len(grid) < 2:
        raise ValueError(
            "A contour, mesh or surface plot needs a grid of 2 or 3 variables, set "
            "it with Dataset.set_grid()."
        )
    if kind == "contour" and variable is None:
        raise ValueError("A contour plot needs the variable to color by.")
    if variable is not None and variable not in source.names:
        raise ValueError(
            f"Unknown variable {variable!r}, the variables are {source.names}."
        )
    chosen = field_zones(source, zones, solution_time, strand_id)
    patches = [
        patch
        for zone in chosen
        if (patch := _patch(zone, kind, grid, variable, blank)) is not None
    ]
    if not patches:
        raise ValueError("There is nothing to plot: no zone holds the grid variables.")
    meta = source.meta
    plot = FieldPlot(
        kind,
        patches,
        labels=tuple(variable_label(meta, name) for name in grid),
        title=source.title,
    )
    if variable is not None:
        plot.color_label = variable_label(meta, variable)
        found = [_shown_values(p) for p in patches]
        found = [values for values in found if values.size]
        low = min((float(v.min()) for v in found), default=0.0)
        high = max((float(v.max()) for v in found), default=1.0)
        if found:
            plot.data_range = (low, high)
        if vmin is None and vmax is None:
            if high <= low:
                pad = abs(low) * 0.01 or 0.5
                low, high = low - pad, high + pad
        else:
            low = low if vmin is None else float(vmin)
            high = high if vmax is None else float(vmax)
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError(
                    f"The color limits run from vmin to vmax, finite and vmin < "
                    f"vmax, got {low} to {high}."
                )
            plot.fixed_limits = True
        plot.vmin, plot.vmax = low, high
    if levels is not None:
        plot.levels = (
            int(levels) if isinstance(levels, Integral) else np.asarray(levels, float)
        )
    return plot


def _shown_values(patch: Patch) -> npt.NDArray[np.floating]:
    """Return the finite values of the cells *patch* draws, for the color range."""
    if patch.values is None:
        return np.zeros(0)
    if patch.grid is not None:
        values = patch.values
    elif patch.nodal:
        corners = [c.ravel() for c, _ in patch.polygons]
        values = patch.values[np.unique(np.concatenate(corners))] if corners else []
    else:
        owners = [cells for _, cells in patch.polygons]
        values = patch.values[np.concatenate(owners)] if owners else []
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]
