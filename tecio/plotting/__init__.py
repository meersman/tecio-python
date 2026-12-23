"""Plotting of datasets and zones, with matplotlib by default.

``ds.plot()`` and ``tecio.plot(ds)`` set up a plot from what the dataset knows
(grid, labels, units, zone labels, solution times) and return the matplotlib
axes. matplotlib is imported only to draw, install it with the ``plot`` extra.
"""

from ._accessor import PlotAccessor, plot
from ._backends import ENTRY_POINT_GROUP, get_backend, register_backend, set_backend

__all__ = [
    "ENTRY_POINT_GROUP",
    "PlotAccessor",
    "get_backend",
    "plot",
    "register_backend",
    "set_backend",
]
