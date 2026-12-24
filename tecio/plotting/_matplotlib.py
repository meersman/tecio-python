"""The matplotlib backend: draws a spec into matplotlib axes."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ._spec import FieldPlot, LinePlot, Patch

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["draw_field", "draw_lines"]


def _pyplot() -> Any:
    """Return :mod:`matplotlib.pyplot`.

    Raises:
        ImportError: If matplotlib is not installed, with how to install it.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover
        raise ImportError(
            "Plotting needs matplotlib: pip install 'tecio-python[plot]'."
        ) from error
    return plt


def _append_label(current: str, new: str) -> str:
    """Return the axis label *current* with the labels of *new* it lacks."""
    if not current:
        return new
    have = current.split(", ")
    missing = [part for part in new.split(", ") if part and part not in have]
    return ", ".join([current, *missing])


def _twin(ax: Any) -> Any:
    """Return the axes on the right of *ax*, made once and kept with it."""
    twin = getattr(ax, "_tecio_twin", None)
    if twin is None:
        twin = ax.twinx()
        ax._tecio_twin = twin
    return twin


def draw_lines(
    spec: LinePlot, ax: Any = None, legend: bool | None = None, **kwargs: Any
) -> Any:
    """Draw *spec* and return its axes, an array of them for several panels.

    Args:
        spec: The lines and labels.
        ax: Axes to draw into, a sequence of one per panel for several, 3-D axes
            for lines in 3-D. New ones are made by default.
        legend: Show the legend. By default when a panel has more than one line.
        **kwargs: Passed to :meth:`matplotlib.axes.Axes.plot` for every line.
            ``label`` names the line of a plot of one line.

    Returns:
        The axes, or a NumPy array of them for several panels.

    Raises:
        ValueError: If *ax* does not have one axes per panel, or is not 3-D for
            lines in 3-D, or ``label`` is given for several lines.
    """
    plt = _pyplot()
    label = kwargs.pop("label", None)
    if label is not None:
        if len(spec.lines) != 1:
            raise ValueError(
                f"label= names one line, this plot has {len(spec.lines)}. Set "
                "Zone.label or Dataset.labels instead."
            )
        spec.lines[0].label = str(label)
    three_d = spec.zlabel is not None
    panels = spec.num_panels
    new = ax is None
    if new and three_d:
        axes = [plt.figure().add_subplot(projection="3d")]
    elif new:
        _, grid = plt.subplots(panels, 1, sharex=True, squeeze=False)
        axes = list(grid[:, 0])
    else:
        axes = list(np.atleast_1d(np.asarray(ax, dtype=object)).ravel())
        if len(axes) != panels:
            raise ValueError(f"The plot has {panels} panels, ax gives {len(axes)}.")
        if three_d and axes[0].name != "3d":
            raise ValueError(
                "Lines in 3-D need 3-D axes, projection='3d'. Name x and y for a "
                "plot in 2-D."
            )

    twins: dict[int, Axes] = {}
    two_sided = {line.panel for line in spec.lines if line.secondary}
    for line in spec.lines:
        target = axes[line.panel]
        options: dict[str, Any] = kwargs
        if line.panel in two_sided and "color" not in kwargs and "c" not in kwargs:
            # The axes on the right has colors of its own, count both sides
            twin = _twin(target)
            drawn = len(target.get_lines()) + len(twin.get_lines())
            options = {**kwargs, "color": f"C{drawn % 10}"}
        if line.secondary:
            target = twins.setdefault(line.panel, _twin(target))
        points = (line.x, line.y) if line.z is None else (line.x, line.y, line.z)
        target.plot(*points, label=line.label, **options)

    for panel, target in enumerate(axes):
        left, right = spec.ylabels[panel]
        target.set_ylabel(_append_label(target.get_ylabel(), left))
        if panel in twins:
            twins[panel].set_ylabel(_append_label(twins[panel].get_ylabel(), right))
        handles, labels = target.get_legend_handles_labels()
        if panel in twins:
            more = twins[panel].get_legend_handles_labels()
            handles, labels = handles + more[0], labels + more[1]
        if legend or (legend is None and len(handles) > 1):
            target.legend(handles, labels)
        if spec.equal_aspect and panel not in twins:
            if three_d:
                target.set_aspect("equal")
            else:
                target.set_aspect("equal", adjustable="datalim")
    axes[-1].set_xlabel(_append_label(axes[-1].get_xlabel(), spec.xlabel))
    if three_d:
        axes[0].set_zlabel(_append_label(axes[0].get_zlabel(), spec.zlabel or ""))
    if new and spec.title:
        axes[0].set_title(spec.title)
    return axes[0] if panels == 1 else np.asarray(axes, dtype=object)


# Above this many polygons matplotlib's 3-D axes get slow, they sort every one
LARGE_3D = 200_000


def _levels(spec: FieldPlot) -> Any:
    """Return the contour levels of *spec*: given, or *levels* nice bands."""
    from matplotlib import ticker

    if not isinstance(spec.levels, np.ndarray):
        if spec.fixed_limits:
            return np.linspace(spec.vmin, spec.vmax, spec.levels + 1)
        return ticker.MaxNLocator(nbins=spec.levels).tick_values(spec.vmin, spec.vmax)
    return np.asarray(spec.levels, dtype=float)


def _extend(spec: FieldPlot, levels: Any) -> Any:
    """Return which ends of the color bar the values shown pass, for its arrows."""
    if spec.data_range is None:
        return "neither"
    low, high = spec.data_range
    return {
        (True, True): "both",
        (True, False): "min",
        (False, True): "max",
    }.get((bool(low < levels[0]), bool(high > levels[-1])), "neither")


def _shaded(color: Any, verts: Any) -> Any:
    """Return *color* lit from above left for each polygon of *verts* ``(m, k, 3)``.

    A polygon without area, a cell collapsed to a line, takes the full color.
    """
    from matplotlib import colors

    rgb = np.asarray(colors.to_rgb(color))
    normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, -1] - verts[:, 0])
    length = np.linalg.norm(normal, axis=1)
    light = np.array([-1.0, -1.0, 2.0]) / np.sqrt(6.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        facing = np.abs(normal @ light) / length
    facing = np.where(np.isfinite(facing), facing, 1.0)
    return np.clip(rgb[None, :] * (0.45 + 0.55 * facing[:, None]), 0.0, 1.0)


def _face_values(patch: Patch, corners: Any, cells: Any) -> Any:
    """Return one value per polygon: its cell's, or the mean of its nodes'."""
    assert patch.values is not None
    if not patch.nodal:
        return patch.values[cells]
    return patch.values[corners].mean(axis=1)


def draw_field(
    spec: FieldPlot,
    ax: Any = None,
    colorbar: Any = None,
    cmap: Any = None,
    **kwargs: Any,
) -> Any:
    """Draw a contour, mesh or surface plot and return its axes.

    Args:
        spec: The cells and labels.
        ax: Axes to draw into, 3-D for a grid of 3 variables. New by default.
        colorbar: Add a color bar to a contour plot, by default yes. Axes, or
            a list of them, put the color bar beside them instead of *ax*.
        cmap: Colormap of a contour plot, matplotlib's default by default.
        **kwargs: Passed to the matplotlib artists, such as ``alpha``, or
            ``color`` and ``linewidth`` of mesh lines.

    Returns:
        The axes.

    Raises:
        ValueError: If *ax* is not 3-D for a grid of 3 variables.
    """
    plt = _pyplot()
    from matplotlib import colors
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.tri import Triangulation

    three_d = spec.dimension == 3
    lines_type: Any
    polys_type: Any
    new = ax is None
    if new:
        ax = plt.figure().add_subplot(projection="3d" if three_d else None)
    elif three_d and ax.name != "3d":
        raise ValueError("A grid of 3 variables needs 3-D axes, projection='3d'.")
    # Empty axes of the caller's own still hold the default box, not data
    had_data = not new and ax.has_data()
    if three_d:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        lines_type = cast(Any, Line3DCollection)
        polys_type = cast(Any, Poly3DCollection)
        total = sum(p.num_polygons for p in spec.patches)
        if total > LARGE_3D:
            warnings.warn(
                f"{total} polygons are slow in matplotlib's 3-D axes, which sort "
                "them all and do not hide those behind others. Pick fewer zones, "
                "or use a 3-D backend.",
                stacklevel=4,
            )
    else:
        lines_type, polys_type = cast(Any, LineCollection), cast(Any, PolyCollection)

    colormap = plt.get_cmap(cmap)
    levels = _levels(spec) if spec.kind == "contour" else None
    extend = "neither" if levels is None else _extend(spec, levels)
    # The norm depends on the levels and colormap alone, so plots sharing them
    # color a value alike. Values past the ends take the end colors, and only
    # the arrows of the color bar tell they are there.
    norm = None if levels is None else colors.BoundaryNorm(levels, colormap.N)
    mesh_style = {"colors": kwargs.pop("color", "k"), "linewidths": 0.5}
    mesh_style["linewidths"] = kwargs.pop("linewidth", mesh_style["linewidths"])
    fill = kwargs.pop("facecolor", "0.8")

    for patch in spec.patches:
        points = patch.points
        segments = [(c, cells) for c, cells in patch.polygons if c.shape[1] == 2]
        faces = [(c, cells) for c, cells in patch.polygons if c.shape[1] > 2]
        if spec.kind == "mesh" or (spec.kind == "contour" and patch.values is None):
            if len(patch.edges):
                ax.add_collection(
                    lines_type(points[patch.edges], **mesh_style, **kwargs)
                )
            continue
        if spec.kind == "surface":
            for corners, _ in faces:
                verts = points[corners]
                shades = _shaded(fill, verts) if three_d else fill
                options: dict[str, Any] = {
                    "facecolors": shades,
                    "edgecolors": shades,
                    "linewidths": 0.2,
                    **kwargs,
                }
                ax.add_collection(polys_type(verts, **options))
            for corners, _ in segments:
                ax.add_collection(lines_type(points[corners], colors=fill, **kwargs))
            continue
        # A contour plot of the patch's values
        assert norm is not None
        for corners, cells in segments:
            artist = lines_type(points[corners], cmap=colormap, norm=norm, **kwargs)
            artist.set_array(np.ma.masked_invalid(_face_values(patch, corners, cells)))
            ax.add_collection(artist)
        if not faces:
            continue
        if three_d:
            for corners, cells in faces:
                values = _face_values(patch, corners, cells)
                shown = np.isfinite(values)
                artist = polys_type(
                    points[corners][shown],
                    facecolors=colormap(norm(values[shown])),
                    edgecolors="none",
                    **kwargs,
                )
                ax.add_collection(artist)
        elif patch.grid is not None and patch.grid_values is not None:
            x, y = patch.grid
            values = np.ma.masked_invalid(patch.grid_values)
            if patch.nodal:
                ax.contourf(
                    x,
                    y,
                    values,
                    levels=levels,
                    cmap=colormap,
                    norm=norm,
                    extend=extend,
                    **kwargs,
                )
            else:
                ax.pcolormesh(x, y, values, cmap=colormap, norm=norm, **kwargs)
        elif patch.nodal:
            from ._cells import triangles

            tri, _ = triangles(faces, points)
            values = patch.values
            assert values is not None
            bad = ~np.isfinite(values)
            mask = bad[tri].any(axis=1)
            if mask.all():
                continue
            grid = Triangulation(points[:, 0], points[:, 1], tri, mask=mask)
            ax.tricontourf(
                grid,
                np.where(bad, 0.0, values),
                levels=levels,
                cmap=colormap,
                norm=norm,
                extend=extend,
                **kwargs,
            )
        else:
            for corners, cells in faces:
                artist = polys_type(
                    points[corners],
                    cmap=colormap,
                    norm=norm,
                    edgecolors="face",
                    **kwargs,
                )
                artist.set_array(
                    np.ma.masked_invalid(_face_values(patch, corners, cells))
                )
                ax.add_collection(artist)

    _finish_field(ax, spec, new, three_d, had_data)
    colored = any(patch.values is not None for patch in spec.patches)
    if norm is not None and colored and colorbar is not False:
        mappable = ScalarMappable(norm=norm, cmap=colormap)
        beside = ax if colorbar is None or colorbar is True else colorbar
        ax.figure.colorbar(mappable, ax=beside, label=spec.color_label, extend=extend)
    return ax


def _finish_field(
    ax: Any, spec: FieldPlot, new: bool, three_d: bool, had_data: bool
) -> None:
    """Scale the axes to the data, label them and make their scales equal."""
    every = np.vstack([p.points for p in spec.patches])
    every = every[np.isfinite(every).all(axis=1)]
    if three_d:
        if every.size:
            ax.auto_scale_xyz(*every.T, had_data=had_data)
        ax.set_zlabel(_append_label(ax.get_zlabel(), spec.labels[2]))
    else:
        if every.size:
            ax.update_datalim(every[:, :2])
        ax.autoscale_view()
    ax.set_xlabel(_append_label(ax.get_xlabel(), spec.labels[0]))
    ax.set_ylabel(_append_label(ax.get_ylabel(), spec.labels[1]))
    if spec.equal_aspect:
        ax.set_aspect("equal")
    if new and spec.title:
        ax.set_title(spec.title)
