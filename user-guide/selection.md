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
plane = zone.isel(k=-1)  # the last K plane, an IJ zone
window = zone.isel(i=slice(10, 50), j=slice(None, None, 2))
line = zone.isel(i=0, j=0)  # a K line
side = ds.isel(i=0, deep=True)  # every zone, copied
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

## Combining

```python
ds.merge("other.szplt", merge_grids=True)  # append the zones of a file or Dataset
ds = tecio.Dataset([a.zones[0], b.zones[3]])  # zones of other datasets

ds.write("subset.plt", zones=["wing"], variables=["x", "y", "p"])
```

Variables are combined by name. A variable that is new to the dataset can be
combined with one of another name instead, and `join` sets what happens to the
variables only one side has:

```python
ds.merge("b.plt", variable_map={"pres": "P"})  # {name in b.plt: name in ds}
ds.merge("c.plt", aliases=[("P", "pres", "Pressure")])  # names of one variable
ds.merge("d.plt", aliases="names.alias")  # groups from an alias file
ds.merge("e.plt", join="inner")  # keep only the variables both have
ds.merge("f.plt", join="left")  # keep the variables of ds, add none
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

`isel` is an index-space operation on ordered zones. It does not intersect
a mesh with an arbitrary geometric plane, extract an isosurface, or
interpolate onto another grid. Such geometric operations require additional
numerical algorithms. The current dataset API does not present them as
built-in analysis operations.
