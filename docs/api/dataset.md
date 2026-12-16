# Dataset

{class}`~tecio.Dataset` holds a complete Tecplot dataset in memory: title,
variables, zones, and auxiliary data. It can start empty and be filled, be
read from one or more files of any supported format, or be combined from
other datasets and zones, and it can be written to a file at any point.

```python
import tecio

ds = tecio.Dataset()  # empty
ds = tecio.Dataset("flow.szplt", grid=["X", "Y", "Z"])  # from a file
ds = tecio.Dataset(["step_1.plt", "step_2.plt"])  # several files combined
ds = tecio.Dataset("flow.plt", zones=[0, 2], variables=["X", "Y", "p"])  # a subset
ds = tecio.Dataset({"x": x, "y": y})  # one ordered zone from arrays

ds.write("out.szplt")  # the extension selects the format
```

A dataset mirrors the reader interface. {class}`~tecio.Dataset`,
{class}`~tecio.Zone`, {class}`~tecio.Variable` and {class}`~tecio.AuxData`
expose the properties of {class}`~tecio.TecplotReader`,
{class}`~tecio.TecplotZoneReader`, {class}`~tecio.TecplotVariableReader` and
{class}`~tecio.TecplotAuxDataReader`, and add assignment. All indices are
0-based.

```python
ds.variable_names  # variable names, in order
ds.zones[0]  # Zone, by index or title
ds.zones[0].variables["p"]  # Variable (.values, .value_location, .auxdata)
ds.zones[0]["p"]  # Located array, or PassiveVariable without data
ds.zones[0].dataset is ds  # each object knows its parent
```

## Building and editing

```python
zone = ds.create_ordered_zone(title="plate", data={"x": x, "y": y, "p": p})  # 2-D
mesh = ds.create_fe_zone(
    title="wing", zone_type="FETRIANGLE", node_map=nodes, data={"x": xn, "y": yn}
)

zone["q"] = q  # a new variable, passive in every other zone
zone["q"] = 0.0  # a number fills the zone, float32 and nodal
zone.add_variable("c", 0.0, location="cell")  # the value location can be stated
zone.set_passive("q")  # no data in this zone, None is not accepted
ds.zones.append(other_zone)  # an existing Zone, its variables come along
ds.zones[1] = other_zone
removed = ds.zones.pop(0)  # a Zone that can be added to another dataset
del ds.variable_names["q"]
ds.rename_variable("p", "pressure")
```

Every zone of a dataset holds every variable. A variable created in one zone is
passive in the others, and a variable missing from an added zone is passive in
that zone. The value location of an array is inferred from its shape, pass
`location` to {meth}`~tecio.Zone.add_variable` when a zone has as many nodes as
cells. Grid variables are always nodal.

### Creating zones

One method per zone type. Every argument is a keyword and optional, apart from
`zone_type` where the method covers more than one, and the arguments all of them
share are named alike: `title`, `data`, `locations`, `solution_time`, `strand_id`
and `aux`.

| Method | Topology arguments |
| --- | --- |
| {meth}`~tecio.Dataset.create_ordered_zone` | `dimensions` |
| {meth}`~tecio.Dataset.create_fe_zone` | `zone_type`, `node_map`, `num_nodes`, `num_elements`, `face_neighbors` |
| {meth}`~tecio.Dataset.create_femixed_zone` | `cell_shapes`, `node_maps`, `num_nodes`, `num_elements` |
| {meth}`~tecio.Dataset.create_poly_zone` | `zone_type`, `face_nodes`, `face_left_elements`, `face_right_elements`, `num_nodes`, `num_elements`, `num_faces` |

A zone type that another method creates raises and names that method. The zone
type is not inferred: four nodes per cell is a quadrilateral or a tetrahedron.

A finite-element zone is made from its connectivity, or from the counts it will
have. The counts fix the shape of every array, so arrays are checked as they are
assigned, and the connectivity assigned later is checked against the counts. The
zone has no connectivity yet, and `zone.node_map` is `None`. It can hold and share
variables, but it cannot be converted, matched, or written until it has some, and
`validate()` says so. The repr shows the state.

```python
zone = ds.create_fe_zone(zone_type="FETRIANGLE", num_nodes=4, num_elements=2)
zone  # Zone('Zone 1', FETRIANGLE, initialized, N=4, E=2, no connectivity)
zone["x"], zone["y"] = x, y  # checked against the 4 nodes
zone["c"] = [1.0, 2.0]  # two values, so cell centered
if zone.node_map is None:
    zone.node_map = tris  # checked against 2 cells, 4 nodes
ds.validate()  # raises a ValueError that lists the problems, if any
```

FEMIXED zones assign the sections with {meth}`~tecio.Zone.set_sections`, and poly
zones the faces with {meth}`~tecio.Zone.set_faces`.
{meth}`~tecio.Zone.share_connectivity` takes the connectivity of a zone of the
same type and counts.

### Ordered zone shapes

An ordered zone holds its arrays with the axes of `dimensions` that have more
than one node, so the shape is the same for every variable and arithmetic
between them always works. Dimensions of `(4, 3, 1)` give a nodal shape of
`(4, 3)` and a cell shape of `(3, 2)`, and `(4, 1, 2)` gives `(4, 2)` and `(3, 1)`.
{attr}`~tecio.Zone.shape`, {attr}`~tecio.Zone.cell_shape` and
{attr}`~tecio.Zone.active_axes` report them.

```python
zone = ds.create_ordered_zone(title="plate", dimensions=(4, 3))
zone.shape, zone.cell_shape  # (4, 3), (3, 2)
zone["p"] = np.ones((4, 3, 1))  # padded input is accepted, stored as (4, 3)
zone["c"] = np.ones(6)  # a flat array fills the cells in Fortran order
zone["x"] = np.ones((3, 4))  # ValueError, lists the shapes that fit
```

Input is accepted as the natural shape, the shape padded with trailing ones, or a
flat array, which is read in Fortran order (the first index varies fastest, as
in Tecplot files). A NumPy array made in C order is not transposed by this, so
pass an array of the right shape rather than a flat one when the order matters.
A scalar fills the zone. Shapes that fit both the nodes and the cells need
`location`.

The dimensions of a zone come from its first nodal array, or from
{meth}`~tecio.Zone.initialize`. Until then the zone is uninitialized: scalars,
cell centered arrays and passive variables are held as given, the arrays cannot be
read or written, and nothing can be shared from the zone. Assigning the first
nodal array checks everything held against the new dimensions, and changes
nothing if any of it does not fit.

```python
zone = ds.create_ordered_zone(title="later")  # no dimensions yet
zone.add_variable("t", 300.0)  # held until the dimensions are known
zone.add_variable("c", np.ones((3, 2)), location="cell")
zone.is_initialized  # False
zone.initialize((4, 3))  # or assign a nodal array
zone["t"].shape  # (4, 3)
```

Zones that share an array must have identical dimensions, `(4, 2, 1)` does not
share with `(4, 1, 2)` or `(8, 1, 1)`. A zone that is not initialized takes the
dimensions of the zone it shares from. This holds whether the array comes from a
`Variable`, a whole `zone[name]` array or `get_array`, with or without a dataset,
and the value location of the source is used too. An array of the same variable
that another zone holds is recognized only inside a dataset.

When a zone is built from arrays of different shapes, the locations are inferred
if one reading fits them all. Coordinates (the grid variables) and arrays stated
nodal fix the dimensions, an array that then fits only the cells is cell centered.

```python
ds.create_ordered_zone(data={"x": x, "y": y, "p": p})  # x, y (4, 3), p (3, 2)
ds.create_ordered_zone(data=data, locations={"p": "cell"})  # or state it
```

Arrays are stored as given, not copied. They belong to the zone once assigned:
changing the shape or type of one in place (`resize`, assigning `shape`) is not
supported. {meth}`~tecio.Dataset.validate` finds it, see below.

{meth}`~tecio.Dataset.set_passive`, {meth}`~tecio.Zone.set_passive` and
{meth}`~tecio.Variable.set_passive` are the only way to drop data. `None` is
not accepted as a value anywhere.

## Located arrays and passive variables

`zone["p"]` is a {class}`~tecio.Located` array, a NumPy array that knows its
value location. Arithmetic keeps the location and assigning the result back
keeps it too. Values at different locations cannot be combined by an operator or
any NumPy function, convert one first. Slices, masks and reductions give plain
arrays and numbers.

A result keeps the location only while every value stays where it is: arithmetic,
`np.sqrt`, `np.clip`, `np.where` and the like. Anything that reorders, reshapes,
selects or broadcasts (`.T`, `reshape`, `ravel`, `np.sort`, `np.stack`, `@`,
`np.dot`) gives a plain array. In-place writes into shared data are guarded alike
however they are spelled (`out=`, `ufunc.at`, `fill`, `sort`, `np.copyto`, item
assignment): the owner warns with {class}`~tecio.SharingWarning`, a sharer raises.
Two limits remain. A plain view made before the data was shared, such as
`np.asarray(zone["p"])` or `variable.values`, writes straight into the data. And
arrays of different zones can be combined when their shapes and locations agree,
which is what time steps of one mesh need.

```python
q = zone["p"].as_nodal() * zone["x"]  # cell values to nodes, then multiply
zone["q"] = q  # nodal, as q is
zone["r"] = zone["x"].as_cell_centered()  # mean of the nodes of each cell
zone["s"] = zone["p"].as_nodal(method="inverse_distance")  # needs the grid
```

{meth}`~tecio.Located.as_nodal` averages the cells around each node by default,
or weights them by the inverse of the distance between the node and the cell
center. Ordered, finite-element, FEMIXED and polytope zones are all supported.

A variable with no data in a zone gives a {class}`~tecio.PassiveVariable`. It
acts as an empty array that bypasses every check: reductions give `nan`, `sum`
gives zero, and arithmetic on it gives a passive variable again, so a
calculation never fails because a zone lacks a variable.

```python
peak = np.nanmax([z["p"].max() for z in ds.zones])  # passive zones give nan
zone["q"] = zone["a"] + zone["b"]  # passive if a or b is
```

## Adding computed variables

{meth}`~tecio.Dataset.add_variable` adds a variable to the zones in one call,
from `values` or from `func`. It never overwrites data, and all zones are
computed before any is changed.

```python
ds.add_variable("speed", lambda z: np.hypot(z["u"], z["v"]))  # func(zone)
ds.add_variable("t0", 300.0)  # a number, float32
ds.add_variable("id", [a, b, c], dtype="int32")  # one entry per zone
ds.add_variable("q", func=f, location="cell", zones=["wing"])
```

With `location`, the zone given to `func` converts the variables it reads to
that location. Division by zero inside a calculation is clamped with
{func}`~tecio.ignore_divide_by_zero`, or `ignore_divide_by_zero=True`:

```python
with tecio.ignore_divide_by_zero():
    for zone in ds.zones:
        zone["q"] = zone["p"] / zone["rho"]
```

## Sharing

Zones share variable data, and connectivity, by holding the same array
objects. There is no record of which zone shares from which: when the dataset
is written, the first zone holding an array writes it and later zones share
it. Sharing therefore survives removing, reordering or combining zones, and
writing a subset.

```python
second["x"] = first["x"]  # share by assigning the same array
ds.share_variables(["x", "y"], source=0)  # every zone shares the grid of zone 0
ds.share_connectivity(source=0)

ds.merge_grids()  # find zones with the same grid and share it
ds.merge_connectivity()

ds.branch_sharing()  # give every zone its own copy
ds.branch_sharing(variables=["p"], zones=["wing"])  # only some
ds.branch_connectivity()

zone.variables["x"].sharing.source  # the zone that holds the data first
zone.variables["x"].sharing.zones  # every zone that shares it
zone.connectivity_sharing  # the same for the connectivity
```

Changing an array that other zones share is not blocked, but it changes them
all, so it is announced with a {class}`~tecio.SharingWarning`. A zone that only
shares an array is read-only, assign a new array to it instead. Use
{meth}`~tecio.Dataset.branch_sharing` to give a zone its own copy first.

{meth}`~tecio.Dataset.merge_grids` compares a zone with the earlier zones of its
type and size, cheapest check first: the range of each grid variable, then the
values in the order they are stored. The same unstructured grid can also be
stored with its nodes and cells in another order. Such a classic finite-element
or FEMIXED zone is matched node by node and cell by cell, with
{func}`~tecio.match_nodes` and {func}`~tecio.match_cells`, and its other
variables are put in the order of the zone it then shares from. Pass
`reorder=False` to share only grids stored in the same order.

A variable that is passive in every zone is valid and is written as passive. A
zone with no data of its own among the written variables, every variable passive
or shared, cannot be written and raises a `ValueError`. Pass
`skip_empty_zones=True` to skip such zones, each with an
{class}`~tecio.EmptyZoneWarning`.

Each ordered zone needs at least as many active nodal variables, own or shared, as
its cell dimension, and at least one, so the file can be read back. An
uninitialized zone cannot be written. Integers are written exactly: a value
outside the range of the stored type raises a `ValueError` instead of wrapping, and
a PLT file holds integers exactly up to 2**24 with `precision="single"` and 2**53
otherwise.

## Validating

`validate()` checks that data is consistent and can be written. It has the same
form on {meth}`~tecio.Dataset.validate`, {meth}`~tecio.Zone.validate` and
{meth}`~tecio.Variable.validate`. By default it raises one `ValueError` that lists
every problem. With `raise_errors=False` it returns the problems as a list of
strings, empty when there are none.

```python
ds.validate()  # raises ValueError listing every problem
problems = ds.validate(raise_errors=False)  # [] if consistent
ds.zones["wing"].validate(variables=["x", "y", "p"])
ds.validate(format="szplt")  # also what SZPLT cannot store exactly
ds.validate(format="plt", precision="single")
```

Each class checks what it keeps and collects the problems of what it holds. A
variable must have the shape its zone gives its value location and a numeric type.
A zone must be initialized, and needs the nodal variables its cell dimension
requires, unless the dataset is a SOLUTION file, which takes its grid from another
file. The dataset checks what no zone sees alone: zones that share an array
need the same dimensions and value location, grid variables must be nodal, and a
variable must be in one nondimensional state in the zones checked.
`format` adds what that file format cannot hold: integers it would not store as they
are, and the zone types its writer refuses (poly zones in SZPLT, FEMIXED zones in PLT
and DAT). Writability depends on the format, so without `format` only what holds for
every format is checked. Arrays are not scanned otherwise, so the cost is small.

An empty list means the data is consistent, not that it can be written: an empty
dataset, or a zone with no data of its own among the variables written, is
consistent. `writable=True` asks the question {meth}`~tecio.Dataset.write` asks, for
the same zones and variables and with the grid variables added the same way, so the
two always agree:

```python
ds.validate(format="szplt", writable=True)
ds.validate(variables=["p"], zones=["wing"], writable=True)  # as write() would
ds.validate(writable=True, grid=False, skip_empty_zones=True)
```

A path as `grid` checks the pair of files that `write(path, grid=grid_path)` would
write: the grid variables as a GRID file and the others as a SOLUTION file. It
implies `writable`, the extension of the path is the `format` unless that is given,
and nothing is created:

```python
ds.validate(writable=True, grid="grid.szplt")  # as write("flow.szplt", grid=...)
```

The problems of either file are found before anything is written.

{meth}`~tecio.Dataset.write` makes this check, with the format of the file, before
it creates anything.

## Slicing ordered zones

{meth}`~tecio.Zone.isel` cuts an ordered zone by node indices, as
`xarray.Dataset.isel` does, without depending on it. The axes are `i`, `j` and `k`,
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
  above it, the last node the cell below it. A stride keeps the cell above each
  selected node, the values of the cells skipped are not averaged in.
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

Grids are shared only when their coordinates are equal. For grids that went through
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

## Reference state

Tecplot 360 looks for the grid, for the variables that hold quantities such as
pressure, and for constants such as the ratio of specific heats in the
`Common.*` dataset auxiliary data. A dataset keeps them apart from
{attr}`~tecio.Dataset.auxdata`, in {attr}`~tecio.Dataset.reference`:

```python
ds.set_grid(x="X", y="Y", z="Z")
ds.set_reference_variable(pressure="p", u="U", v="V", w="W")  # names or indices
ds.set_reference_constant(gamma=1.4, pressure=101325.0, density=1.2)
ds.set_reference_property(incompressible=False)

ds.grid  # ("X", "Y", "Z")
ds.reference.variable  # {"u": "U", "v": "V", "w": "W", "pressure": "p"}
ds.reference.constant  # {"gamma": 1.4, "pressure": 101325.0, "density": 1.2}
ds.reference.property  # {"incompressible": False}
ds.reference.available()  # every keyword that can be set
ds.reference  # a table of what is set and how it is written
```

A reference variable names the variable that holds a quantity
(`Common.PressureVar`), a reference constant is a value
(`Common.ReferencePressure`), and a property is a flag or setting
(`Common.Incompressible`). The `reference_` prefix is not part of a constant's
keyword. The views are read-only, and the setters take `None` to unset an item.
Variables are kept by name, so they follow renamed, reordered, or removed
variables. A file numbers its variables from 1, the shift from the 0-based
indices used here is applied on read and write.

Density is one stored value. It is written as `Common.ReferenceDensity`, or as
`Common.Density` when `incompressible=True`, and read back in the same way. A
file that holds both, or an incompressible file with a reference density, is
settled by fixed rules and a {class}`~tecio.ReferenceWarning` says what was
decided.

Of pressure, temperature, density, stagnation energy and Mach number a file
holds two reference variables, chosen in tiers: pressure and temperature, then
Mach number with one of those, then one of those with density or stagnation
energy, and so on. An `incompressible` dataset leaves out density and Mach number. Those
not written are named in a {class}`~tecio.ReferenceWarning`.

A zone can be marked as a boundary, with `is_boundary` and `boundary_condition`
properties kept in the zone auxiliary data:

```python
zone.set_reference_property(is_boundary=True, boundary_condition="wall")
zone.reference.property  # {"is_boundary": True, "boundary_condition": "wall"}
```

```python
ds = tecio.Dataset("flow.plt", reference=False)  # leave Common.* items unread
ds.write("out.plt", reference=False)  # do not write them
ds.write("out.plt", aux=False)  # no dataset, zone or variable auxiliary data
```

A `Common.*` item of a file that is not a variable number or a value of its
type is left in {attr}`~tecio.Dataset.auxdata` as it is.

## Units and labels

{attr}`~tecio.Dataset.units` and {attr}`~tecio.Dataset.labels` map a variable
name or index to a string. They are stored as variable auxiliary data and
written with the file. Nothing converts or checks them.

```python
ds.units["p"] = "Pa"
ds.units.update({"x": "m", 3: "K"})
ds.labels["p"] = "Static pressure"
ds.units  # a table with the dynamic text string, &(AUXVAR[n]:Units)
```

## Nondimensionalization

{meth}`~tecio.Dataset.nondimensionalize` divides variables by a scale and
remembers it, so that {meth}`~tecio.Dataset.redimensionalize` can undo it. The
scale is stored with the variable, written to the file and read back.

```python
ds.set_reference_variable(pressure="p", u="U", v="V")
ds.set_reference_constant(pressure=101325.0, u=100.0)
ds.nondimensionalize()  # the reference variables, by the reference constants
ds.nondimensionalize(["T"], by="max")  # min, max, mean or median over all zones
ds.nondimensionalize("rho", by=1.2)  # a number
ds.redimensionalize()
```

By default new arrays are made, the arrays of the dataset may be shared with
others. `inplace=True` changes them instead.

The scale belongs to the arrays, not to the dataset. Data that replaces
nondimensional data is dimensional, so there is nothing to scale back until it is
nondimensionalized. Datasets and copies that hold the same array agree about it,
also after `inplace=True`, and so do selections, slices and files. A variable that
is nondimensional in some zones and not in others cannot be scaled or written until
the zones agree. `ds.reference.nondimensional()` lists the variables
that are nondimensional, with their scale and method.

An array that is scaled in place changes in every dataset that views it, including
the slices of {meth}`~tecio.Dataset.isel` that are not copies.

## Writing grid and solution files

The grid variables of {meth}`~tecio.Dataset.set_grid` are added to a file in
front of the others when a variable that is not part of the grid is written, so
it can be plotted. `grid=False` writes only what was asked for. A path writes
the grid to a GRID file and everything else to a SOLUTION file:

```python
ds.write("flow.szplt", variables=["p"])  # grid added: x, y, z, p
ds.write("flow.szplt", variables=["p"], grid=False)  # p only
ds.write("flow.szplt", grid="grid.szplt")  # GRID file and SOLUTION file
wing = ds.select(zones=["wing"], variables=["x", "y", "z", "p"])  # no copy
tecio.load_tecplot(["grid.szplt", "flow.szplt"])  # read both
```

Only a dataset with its grid set writes a GRID and a SOLUTION file in one call.
A SOLUTION file needs no nodal variable, so a dataset of cell-centered values only
can be written next to its grid. Both files are checked first and written to
temporary files, and only when both are complete do they replace the files that
exist. A failure leaves both as they were.
The writers write one file each, so a GRID and a SOLUTION file made by hand are
two separate `tecio.open(..., "w", file_type=...)` calls. A SZPLT SOLUTION file
needs its open GRID file, which only `Dataset.write` provides.

`write(..., strict=True)` raises the first warning instead of emitting it, for
example this one, so nothing that departs from Tecplot conventions or from the
consistency of the dataset is written. It leaves no file behind.

A GRID file has as many zones as its SOLUTION file. Zones that share the grid, as in
a transient solution, cannot share it across the two files, so the grid is written
once for each zone and a {class}`~tecio.SharingWarning` says so. A zone that has
solution data but no grid data cannot be written. Loading the two files together
joins them zone by zone, and zones whose grid is equal share it again:

```python
back = tecio.Dataset(["grid.szplt", "flow.szplt"])  # the zones of both, one for one
```

Several SOLUTION files after one GRID file each add the zones of the GRID file again,
sharing its grid. The grid and connectivity of a zone come from the GRID file. Its
solution time, strand and zone properties come from its SOLUTION file, and so do
the zone auxiliary data where both files have the same name. A SOLUTION file with
another number of zones is an error. Without
a GRID file before it, a SOLUTION file is loaded as zones of its own.

A GRID and a SOLUTION file must have the same extension. PLT and DAT files are
written one after the other, because a PLT writer cannot be open twice.
{meth}`~tecio.Dataset.select` returns a dataset with some of the zones and
variables that references the same arrays.

## Face neighbors

Most files do not hold the face neighbors of finite-element cells, Tecplot 360
finds them when it loads the file.
{meth}`~tecio.Dataset.resolve_face_connections` does the same on request, for
FETRIANGLE, FEQUADRILATERAL, FETETRAHEDRON and FEBRICK zones:

```python
ds.resolve_face_connections()
ds.zones[0].get_face_connections(reshape=True)  # rows of (cell, face, neighbor)

ds.write("out.plt")  # resolved connections are not written
ds.write("out.plt", face_connections=True)  # written with the zone
ds.write("out.plt", face_connections=False)  # nor are those read from a file
```

Face neighbors read from a file, or set with
{meth}`~tecio.Zone.set_face_neighbors`, are written by default. SZPLT files do
not hold face neighbors.

## Classes

```{eval-rst}
.. currentmodule:: tecio

.. autosummary::
   :toctree: dataset

   Dataset
   Zone
   Variable
   AuxData
   Located
   PassiveVariable
   Sharing
   SharingWarning
   ReferenceWarning
   ignore_divide_by_zero
   load_tecplot
   find_alias_file
   read_alias_file
```

```{eval-rst}
.. autodata:: tecio.ALIAS_FILE_NAME
```
