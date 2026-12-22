"""The matplotlib backend: draws a spec into matplotlib axes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ._spec import LinePlot

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["draw_lines"]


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
