# Plotting

`ds.plot()` and `tecio.plot(ds)` plot a dataset with matplotlib. They set the
plot up from what the dataset knows and return the matplotlib
{class}`~matplotlib.axes.Axes`, to change further as with any matplotlib plot.
Install matplotlib with the `plot` extra, `pip install "tecio-python[plot]"`.

```python
import numpy as np
import tecio

x = np.linspace(0, 2 * np.pi)
ds = tecio.Dataset()
ds.create_ordered_zone(title="sin", data={"x": x, "y": np.sin(x)})
ds.create_ordered_zone(title="cos", data={"x": x, "y": np.cos(x)})
ax = ds.plot()  # two curves, axes x and y, a legend of sin and cos
```

So far line plots are made, of I-ordered and FELINESEG zones. Contour and
surface plots of 2-D and 3-D zones come in a later release.

## What sets up the plot

- **Axes.** The grid variables, {attr}`~tecio.Dataset.grid` or guessed from
  the names, are x and y. A grid of x, y and z makes lines in 3-D, such as the
  trajectory of the Lorenz system; naming `x` and `y` plots them in 2-D. When
  the grid is set and all axes are grid variables, the axes have equal scales.
- **Zones.** Every line zone goes on the same axes. Boundary zones are hidden
  unless their boundary condition is `"Wall"`, as in Tecplot, which reads them
  from `Common.IsBoundaryZone` and `Common.BoundaryCondition`.
- **Axis labels.** {attr}`~tecio.Dataset.labels`, else the variable names, with
  {attr}`~tecio.Dataset.units` added in brackets unless the label already has
  them. Labels may hold matplotlib math, `"$p/p_\infty$"`.
- **Legend.** {attr}`Zone.label <tecio.Zone.label>`, else the zone titles. It
  shows when there is more than one line.
- **Title.** The dataset title, if it has one.

Labels are stored as auxiliary data, so they are written with the file and
Tecplot 360 shows them as dynamic text.

```python
ds.labels["y"] = "$V_{out}$"
ds.units["y"] = "V"
ds.zones["sin"].label = "Sine"
```

## Line plots

{meth}`ds.plot.line <tecio.plotting.PlotAccessor.line>` plots `y` against `x`
for every line zone. `x` defaults to the first grid variable, else the first
variable, and `y` to the second grid variable, else the variable after `x`.

```python
ds.plot.line(x="mdot", y="OPR")
ds.plot.line(x="mdot", y=["OPR", "TPR"])  # one axis, labels joined
ds.plot.line(x="mdot", y=["OPR", "TPR"], secondary_y="TPR")  # TPR on the right
ds.plot.line(x="mdot", y=["OPR", "TPR"], subplots=True)  # one panel each
```

Legend entries name what tells the lines apart: the zone when there are several
zones, the variable when several share a panel, both as
`"nosetip, overall pressure ratio"`. Keywords such as `color`, `marker` or
`linestyle` go to {meth}`matplotlib.axes.Axes.plot`, and `label` names the
line of a plot of one line. `ax=` draws into existing axes, extending their
labels and legend; each call names its own lines.

Tabular data is often stored in another order than its lines join. `sort_by`
joins the points in the order of a variable, and `group_by` draws one line for
each value of a variable:

```python
# The cane curve of a compressor: mass flow against pressure ratio, by back pressure
ds.plot.line(x="mdot", y="OPR", sort_by="p_back")
# One speed line each, labeled "N_corr = 0.9"
ds.plot.line(x="mdot", y="OPR", sort_by="p_back", group_by="N_corr")
```

`blank` leaves out the points where a {class}`~tecio.Criterion` is true,
breaking the line there, without changing the data. It plots
`zone.where(~criterion)`, see {doc}`selection`.

```python
ds.plot.line(blank=tecio.var("Mach") > 1)
```

## Transient data

Of transient zones, the last solution time shows; static zones (strand 0) show
at every time. `solution_time` takes `"first"`, `"last"` or one of
{attr}`~tecio.Dataset.solution_times`, matched exactly, and `strand_id` one or
more strands.

```python
for t in ds.solution_times:
    ax = ds.plot(solution_time=t)
    ax.figure.savefig(f"frame_{t:08.4f}.png")
```

`zones=` picks zones by index or title, or by a function of the zone, and then
all their times show unless `solution_time` is given.

## Other plotting libraries

Plots are worked out apart from drawing them, as arrays and labels a backend
draws, so other libraries can draw them. {func}`tecio.plotting.set_backend`
picks the library of all plots, `backend=` that of one. A library registers with
{func}`tecio.plotting.register_backend`, or as an entry point of the group
`tecio.plotting_backends`, as for pandas.
