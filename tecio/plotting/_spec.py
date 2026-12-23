"""What to draw, worked out from a dataset without a plotting library.

A backend draws a spec: arrays and strings only, so another library can draw the
same plot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

__all__ = ["FieldPlot", "Line", "LinePlot", "Patch"]


@dataclass
class Line:
    """One line: points joined in order, broken where a value is NaN."""

    x: npt.NDArray[np.floating]
    y: npt.NDArray[np.floating]
    label: str
    z: npt.NDArray[np.floating] | None = None
    panel: int = 0
    secondary: bool = False


@dataclass
class LinePlot:
    """Lines of one or more panels, with the labels of their axes.

    ``ylabels[panel]`` holds the labels of the left and the right y axis of a
    panel, the right one empty without lines on it. With *zlabel* the lines are
    in 3-D, one panel.
    """

    lines: list[Line]
    xlabel: str
    ylabels: list[tuple[str, str]]
    zlabel: str | None = None
    title: str = ""
    equal_aspect: bool = False
    zones: list[str] = field(default_factory=list)

    @property
    def num_panels(self) -> int:
        """Number of panels, one per subplot."""
        return len(self.ylabels)


@dataclass
class Patch:
    """The cells of one zone to draw.

    *polygons* are blocks of polygons of one corner count with the cell of each:
    segments of line zones, faces of surface zones, outer faces of volume zones.
    *points* holds the coordinates of the nodes, ``(n, 2)`` or ``(n, 3)``.
    *values* are those of the colored variable, at the nodes or by cell, ``None``
    for a plot without one or a zone where it is passive. An ordered surface in
    2-D also has *grid*, its coordinates as 2-D arrays, and *grid_values*, for
    contours on the structured grid.
    """

    label: str
    points: npt.NDArray[np.floating]
    polygons: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]
    edges: npt.NDArray[np.int64]
    values: npt.NDArray[np.floating] | None = None
    nodal: bool = True
    grid: tuple[npt.NDArray[np.floating], ...] | None = None
    grid_values: npt.NDArray[np.floating] | None = None

    @property
    def num_polygons(self) -> int:
        """Number of polygons."""
        return sum(len(cells) for _, cells in self.polygons)


@dataclass
class FieldPlot:
    """Zones drawn by their cells: a contour, mesh or surface plot.

    *kind* is ``"contour"`` (colored by a variable), ``"mesh"`` (cell edges) or
    ``"surface"`` (filled cells of one color). The color range *vmin* to *vmax*,
    in *levels* bands, is shared by all patches. With *fixed_limits*, given by
    the user, the bands run from *vmin* to *vmax* exactly, else they may round
    outwards to nice values. *data_range* is the least and largest value of the
    cells shown, ``None`` without any.
    """

    kind: str
    patches: list[Patch]
    labels: tuple[str, ...]
    color_label: str = ""
    vmin: float = 0.0
    vmax: float = 1.0
    levels: int | npt.NDArray[np.floating] = 20
    fixed_limits: bool = False
    data_range: tuple[float, float] | None = None
    title: str = ""
    equal_aspect: bool = True

    @property
    def dimension(self) -> int:
        """2 or 3, the number of axes."""
        return len(self.labels)
