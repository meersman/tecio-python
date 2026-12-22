# Plotting (design draft)

Status: agreed design, not implemented. Not part of the built documentation.

## Goal

Automate the setup of plotting a `Dataset` with matplotlib, as `DataFrame.plot`
does in pandas. tecio does not add plotting classes: every call returns
matplotlib objects. tecio automates:

- finding the grid and choosing 2-D or 3-D axes;
- looping over the visible zones and adding them all to one `Axes`;
- one color range and one colorbar across the zones of a call;
- axis, colorbar and legend labels from labels and units stored as aux data.

## Entry points

- `ds.plot(...)` and `tecio.plot(ds, ...)` are the same call. They return the
  matplotlib `Axes`.
- `ds.plot` also has one method per plot type: `.line`, `.scatter`, `.contour`,
  `.mesh`, `.surface`, `.vector`.
- `ds.zones[i].plot(...)` plots one zone.
- `ax=` draws into existing axes. Other keyword arguments go to the matplotlib
  call.
- `zones=` takes the usual zone keys, or a predicate such as
  `lambda z: z.reference.boundary_condition == "Wall"`.
- `backend=` is reserved for other backends, chosen as in pandas: a global
  option and an entry-point group, `tecio.plotting_backends`. Inside, preparing
  the data is kept apart from the matplotlib calls so that a backend only draws.
  PyVista is the natural second backend for 3-D; Plotly is the one for
  interactive plots.
- matplotlib is an optional extra, `tecio-python[plot]`. It is imported on
  first use, never by `import tecio`.

## Choosing the plot

From each zone's `cell_dimension`:

- **1-D zones** are lines through grid space. With a 1-D grid that is y
  against x; with a 2-D grid, a curve in the plane; with a 3-D grid, a curve in
  3-D. For example, the Lorenz attractor: `ds.plot()` draws the curve, and
  `ds.plot("t")` colors each segment by `t`.
- **2-D zones on a 2-D grid** are filled contours of the variable, or the mesh
  if no variable is given.
- **2-D zones on a 3-D grid** are shaded surfaces, colored by the variable if
  one is given.
- **3-D zones** follow the visibility rules below.

A method (`.mesh`, `.contour`, ...) overrides the choice. Nodal data is shaded
smoothly; cell-centered data is one flat color per cell. Ordered 2-D zones use
`contourf`/`pcolormesh` on their structured arrays; only unstructured zones are
triangulated. Spatial axes have equal aspect; data axes do not.

matplotlib's 3-D axes do not depth-sort, so intersecting surfaces can draw in
the wrong order, and large meshes are slow. Warn above a size limit.

## Default visibility

These rules apply only when `zones=` is not given:

1. Boundary zones (`Common.IsBoundaryZone`) are hidden unless
   `Common.BoundaryCondition` is `"Wall"`, as in Tecplot.
2. Volume zones are hidden when any surface or line zone is still visible.
3. If only volume zones are left, draw their outer faces. For ordered zones
   these are the six I/J/K limit faces; for FE zones, the faces with no
   neighbor.
4. Static zones (strand 0) are shown at every solution time.

## Line plots

```python
ds.plot.line(x="mdot", y="OPR")
ds.plot.line(x="mdot", y=["OPR", "TPR"], secondary_y="TPR")
ds.plot.line(x="mdot", y=["OPR", "TPR"], subplots=True)
ds.plot.line(x="mdot", y="OPR", sort_by="p_back")                  # cane curve
ds.plot.line(x="mdot", y="OPR", sort_by="p_back", group_by="N_corr")  # speed lines
```

- **`x`:** the given variable. If none is given, the grid's x variable if one
  is set; otherwise the first variable.
- **`y`:** the given variable or list. If none is given, the second grid
  variable if set; otherwise the next variable after `x`.
- **`sort_by`** sets the order points are joined in.
- **`group_by`** splits a zone into one curve per distinct value, labeled
  `"N_corr = 0.9"`.

Neither changes the data.

**Y-axis label:** the labels of all y variables, joined with commas. It also
appends when a later call adds to the same `ax`. The user fixes it with
`ax.set_ylabel` if it reads badly.

**Legend entries:**

| Plotted | Entry |
|---|---|
| several zones, one y | zone label |
| one zone, several y | y label |
| several zones and several y | `"nosetip, overall pressure ratio"` |

The legend is hidden when it has only one entry.

## Labels and annotations

These are stored as aux data, so Tecplot dynamic text reads them too:

- **Variables:** `ds.labels[name]`, else the variable name. ` [units]` from
  `ds.units` is added unless the text already contains it (`X [m]`).
- **Zones:** a new `zone.label` property, stored as the zone aux item `Label`,
  else the zone title.
- **Axes title:** `ds.title`, if it is not the default.

Labels are plain strings, so matplotlib mathtext (`$p/p_\infty$`) works.

## Colors

- **Range:** one color range across all zones of a call, with one colorbar
  labeled from the variable.
- **Non-finite values:** NaN and inf are left out of the range and drawn as
  blanked.
- **Two variables:** two calls on the same `Axes`, each with its own colormap
  and colorbar:

```python
ax = ds.plot.surface("p", zones=walls, cmap="viridis")
ds.plot.contour("Mach", zones="slice", cmap="magma", ax=ax)
```

## Solution times

- `solution_time=` picks one time by exact match. The default is the last
  time.
- `strand_id=` limits which transient strands are drawn. Strand 0 is always
  drawn.
- New: `ds.solution_times`, the sorted distinct times of the transient zones.

```python
for t in ds.solution_times:
    ax = ds.plot("pressure", solution_time=t)
```

The docs show recipes for writing images and for `matplotlib.animation`.

**Open question:** whether `solution_time="all"` returns a list of `Axes`.
Decide after measuring figure cost on a realistic mesh.

## Blanking and filtering

Criteria are written with Python operators on `tecio.var(...)`:

```python
crit = (tecio.var("Mach") > 1.2) | (tecio.var("y") >= tecio.var("x"))
```

- **Comparisons:** `<`, `<=`, `==`, `>=`, `>`, `!=`, against a constant or
  another variable. `==` is exact, as in Tecplot.
- **Combining:** `&`, `|`, `~`.
- **Nodal criteria on cells:** a cell is blanked when any of its corners
  matches (`cells="any"`, the default), or only when every corner matches
  (`cells="all"`).
- **Escape hatch:** a callable `lambda zone: mask`.

**In a plot, `blank=`** hides the matching cells or points and leaves the data
alone. Lines break at blanked points.

**As data, `zone.where(crit)` and `ds.where(crit)`** return new zones from the
cells where `crit` is true, like logical indexing, so `where(~c)` keeps what
`blank=c` shows. (Implemented; pandas `DataFrame.where` instead keeps the shape
and fills NaN, xarray's `where(..., drop=True)` is the filtering form.)

- **FE and poly zones:** the kept cells, with node maps renumbered so they keep
  only the nodes those cells use.
- **1-D ordered zones:** one zone of the kept points, like logical indexing. A
  plot of it joins across the removed points; use `blank=` to show the gaps.
- **2-D and 3-D ordered zones:** an error. Convert first with a new
  `zone.to_fe()` (I, IJ, IJK zones to FELINESEG, FEQUADRILATERAL, FEBRICK), or
  cut index ranges with `Zone.isel`.

**Plot-side thinning:** `stride=` or `max_points=` for scatter and vector
plots.

## Out of scope for now

- Slices
- Isosurfaces
- Streamlines
- Built-in animation and image export
