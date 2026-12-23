# Selecting, slicing and combining data

There are two distinct forms of selection: choosing zones and variables
without changing their topology, and choosing a portion of an ordered zone
in index space.

## Selecting zones and variables

Zone and variable selectors use zero-based indices or exact names.
Direct title-based lookup returns the first zone with a matching title;
use indices to distinguish duplicate titles. A slice of a zone collection
retains the sequence interface. To obtain another
dataset, use {meth}`~tecio.Dataset.select`.

```python
wall = ds.select(zones=["wing"], variables=["x", "y", "z", "qdot"])
```

The selected dataset references the existing arrays. For independent data
use `wall.copy(deep=True)`. A shallow copy, like selection, may retain
array aliases across datasets. The selected zone titles and variable names
are still meaningful; the order in the selection becomes the order in the
new dataset.

## Slicing ordered zones

{meth}`~tecio.Zone.isel` cuts an ordered zone by node indices, in the spirit of xarray's index-based selection. The axes are `i`, `j` and `k`,
and an index is an integer or a slice. {meth}`~tecio.Dataset.isel` cuts the same part
from every zone and keeps the sharing between them.

```python
plane = zone.isel(k=-1)  # the last K plane
```

```{figure} ../_static/dataset/index-slice.svg
:alt: Six nodes become four when selecting nodes 1 through 4, retaining three cell intervals.
:class: dark-light tecio-diagram
:width: 100%

A slice is specified in terms of node indices.
```

- An integer removes the axis, and the axes left are renumbered, so `i=0` of an IJK
  block is a zone of the old J and K. `squeeze=False`, or a slice of one node, keeps
  the axis with one node. Nothing is moved, only the dimensions change.
- Nodal variables are cut at the nodes. A cell-centered variable keeps the cells
  between the nodes: nodes 10 to 49 hold cells 10 to 48. One node keeps the cell
  above it, the last node the cell below it. A stride keeps the selected cell
  values rather than averaging skipped cells. A strided result is therefore
  an index selection, not conservative coarsening.
- The arrays are views of the data of the zone unless `deep=True`, so a slice is
  cheap, changes the original when written to, and keeps the whole array alive. A
  view with a stride is stored and written as it is. Zones of a dataset that share
  an array share the slice of it, the zone alone cannot know of the others.
- The title, solution time, strand, auxiliary data and the properties of the zone,
  such as `is_boundary` and its boundary condition, are copied. A slice at another
  boundary needs them set again. The nondimensional state of the data comes along.
  Ordered zones have no connectivity to cut.

## Filtering by value

{func}`tecio.var` names a variable to compare with a number or another variable.
The comparisons combine with `&` (and), `|` (or) and `~` (not) into a
{class}`~tecio.Criterion`, which holds names rather than arrays, so one
criterion applies to every zone. Put each comparison in parentheses.

```python
from tecio import var

crit = (var("Mach") > 1.2) | (var("y") >= var("x"))
mask = crit.mask(zone)  # a boolean array of the zone's nodes or cells
```

{meth}`~tecio.Zone.where` works as in xarray: the zone keeps its shape, and
values where the criterion is false become NaN, or the value given as `other`,
which a plot leaves out. {meth}`~tecio.Dataset.where` does it for every zone.

```python
fast = ds.where(var("Mach") > 1.0)
```

- Nodal variables are filled at the nodes that fail. Cell-centered ones are
  filled at the cells that fail: a cell meets a nodal criterion when all its
  nodes do, or any of them with `cells="any"`. A node meets a cell-centered
  criterion when any cell around it does.
- The grid variables of a surface or volume zone keep their values, since a plot
  needs finite coordinates. A line zone fills them too, so a line plot breaks
  there.
- Integer variables become floating point to hold NaN.
- `nan` compares as in NumPy, false except for `!=`, and a variable that is
  passive in a zone counts as `nan`.

With `drop=True` what fails is cut away, and what remains is still filled:

- An ordered zone drops each I, J or K index where nothing is kept, as xarray
  drops labels, and stays ordered. A 1-D zone keeps the points that meet the
  criterion. Cell-centered data has no values between nodes that were not
  neighbors, so dropping indices between kept ones raises for it.
- A finite-element zone keeps the cells that meet the criterion and the nodes
  they use. Polygonal and polyhedral zones cannot drop cells yet.
- {meth}`~tecio.Dataset.where` leaves out zones where nothing is kept.

{meth}`~tecio.Zone.to_fe` makes an ordered zone a FELINESEG, FEQUADRILATERAL or
FEBRICK zone, numbered as the ordered arrays are stored, for cells to be dropped
one by one.

## Combining

```python
ds.merge("other.szplt")
```

Variables are combined by name. A variable that is new to the dataset can be
combined with one of another name instead, and `join` sets what happens to the
variables only one side has:

```python
ds.merge("b.plt", variable_map={"pres": "P"})
```

| `join` | Variables kept |
| --- | --- |
| `"outer"` (default) | Those of both, passive in zones of the side lacking them. |
| `"inner"` | Those both have, the others are removed from the dataset. |
| `"left"` | Those of the dataset, new ones are not added. |

An alias file holds one group of names per line, separated by semicolons, and
`#` starts a comment line:

```text
# coordinates
X;x;CoordinateX
P;pres;Pressure
```

With `aliases=True`, the default, the file {data}`~tecio.ALIAS_FILE_NAME` is
used if it is found in the current directory, its parent, or the home directory.
`aliases=False` uses none. An alias never replaces a name the dataset already
has, and {class}`~tecio.Dataset` takes the same argument when it is created from
several files.

Automatic grid matching is exact by default. For grids that went through
a text file, pass `rtol` to {meth}`~tecio.Dataset.merge_grids` (`grid_rtol` to
{meth}`~tecio.Dataset.merge`): the tolerance is `rtol` times the largest extent of
the grid in any direction, so it does not depend on where the origin is. A merge
that fails, grid matching included, leaves the dataset as it was: the zones, the
variables, and the arrays and connectivity that matching had already replaced.

A zone that belongs to a dataset is not moved when it is added to another one.
The other dataset gets a zone of its own that references the same arrays, so no
data is copied and values changed in place show in both. Pass `copy=True` to
{meth}`~tecio.Dataset.merge` or {meth}`~tecio.Dataset.add_zone` for independent
arrays.

## Scope of selection

`isel` is an index-space operation on ordered zones, and `where` fills or
drops values as they are. It does not intersect
a mesh with an arbitrary geometric plane, extract an isosurface, or
interpolate onto another grid. Such geometric operations require additional
numerical algorithms. The current dataset API does not present them as
built-in analysis operations.
