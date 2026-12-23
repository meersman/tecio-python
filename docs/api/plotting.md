# Plotting

Plots of datasets and zones, see {doc}`../user-guide/plotting`.
`ds.plot` and `zone.plot` are {class}`~tecio.plotting.PlotAccessor` objects.

```{eval-rst}
.. currentmodule:: tecio

.. autosummary::
   :toctree: plotting

   plot

.. currentmodule:: tecio.plotting

.. autosummary::
   :toctree: plotting

   PlotAccessor
   set_backend
   get_backend
   register_backend
```

Calling `ds.plot(...)` picks the kind of plot:

```{eval-rst}
.. automethod:: tecio.plotting.PlotAccessor.__call__
   :no-index:
```
