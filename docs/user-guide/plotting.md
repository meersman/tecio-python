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

The kind of plot follows from the zones: line zones make a line plot, surface
and volume zones a mesh plot in 2-D or a shaded surface in 3-D, and
`ds.plot("p")` colors them by `p`.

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

## Contour, mesh and surface plots

{meth}`ds.plot.contour <tecio.plotting.PlotAccessor.contour>` colors every zone
by a variable, with one color range over all of them and one color bar labeled
with the variable:

```python
ax = ds.plot.contour("p", levels=15, cmap="viridis")
ds.plot.mesh(ax=ax, color="0.3", linewidth=0.2)  # the cells on top
```

- **In 2-D**, nodal values make filled contours and cell-centered values flat
  cells. Ordered zones are drawn on their structured grid, finite-element and
  polygonal zones on triangles.
- **In 3-D**, surfaces are colored cell by cell; a nodal value by the mean of the
  cell's nodes. Line zones, such as the trajectory of the Lorenz system, are
  colored segment by segment.
- **Volume zones** are hidden while a surface or line zone shows, as in Tecplot,
  so a wall and a field file show the wall. Only volume zones show their outer
  faces. Name them with `zones=` to show them anyway.
- A zone where the variable is passive shows its mesh.
- `blank=` hides the cells where a criterion is true, at any node of the cell.
  In a line plot a hidden segment breaks the line even where both its ends
  belong to segments shown. Sorted or grouped, a line no longer follows the
  cells, so `blank=` hides the points it is true at, and must be nodal for
  nodal points.
- `vmin` and `vmax` bound the colors exactly. Without them the color bands run
  between round values just outside the data shown.

{meth}`~tecio.plotting.PlotAccessor.mesh` draws the edges of the cells and
{meth}`~tecio.plotting.PlotAccessor.surface` fills them with one color, shaded
in 3-D. Two variables with two color bars are two calls on the same axes:

```python
ax = ds.plot.contour("p", zones=walls, cmap="viridis")
ds.plot.contour("Mach", zones=["slice"], cmap="magma", ax=ax)
```

One variable over several subplots, such as one per time, shares a color bar
when the plots have the same `levels`, or `vmin` and `vmax`: leave it off all
but the last and give that one the axes to stand beside.

```python
fig, axes = plt.subplots(len(times), 1, sharex=True)
for ax, time in zip(axes, times):
    last = ax is axes[-1]
    ds.plot.contour(
        "u",
        solution_time=time,
        ax=ax,
        vmin=-0.01,
        vmax=0.01,
        colorbar=axes if last else False,
    )
```

matplotlib's 3-D axes sort the polygons but do not hide those behind others, so
surfaces that cross can show through each other, and many polygons are slow. A
plot of more than 200,000 polygons in 3-D warns.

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
`tecio.plotting_backends`, as for pandas. PyVista, which draws 3-D scenes
properly, is the natural next backend.
