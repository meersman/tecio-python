"""What to draw, worked out from a dataset without a plotting library.

A backend draws a spec: arrays and strings only, so another library can draw the
same plot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

__all__ = ["Line", "LinePlot"]


@dataclass
class Line:
    """One line: points joined in order, broken where a value is NaN."""

    x: npt.NDArray[np.floating]
    y: npt.NDArray[np.floating]
    label: str
    panel: int = 0
    secondary: bool = False


@dataclass
class LinePlot:
    """Lines of one or more panels, with the labels of their axes.

    ``ylabels[panel]`` holds the labels of the left and the right y axis of a
    panel, the right one empty without lines on it.
    """

    lines: list[Line]
    xlabel: str
    ylabels: list[tuple[str, str]]
    title: str = ""
    equal_aspect: bool = False
    zones: list[str] = field(default_factory=list)

    @property
    def num_panels(self) -> int:
        """Number of panels, one per subplot."""
        return len(self.ylabels)
