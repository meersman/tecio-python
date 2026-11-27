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
ds.variables  # variable names, in order
ds.zones[0]  # Zone, by index or title
ds.zones[0].variables["p"]  # Variable (.values, .value_location, .auxdata)
ds.zones[0]["p"]  # ndarray | None, same as get_array("p")
ds.zones[0].dataset is ds  # each object knows its parent
```

## Building and editing

```python
zone = ds.create_zone("plate", data={"x": x, "y": y, "p": p})  # ordered, 2-D arrays
mesh = ds.create_zone("wing", "FETRIANGLE", {"x": xn, "y": yn}, node_map=nodes)

zone["q"] = q  # a new variable, passive in every other zone
zone["q"] = None  # passive here too
ds.zones.append(other_zone)  # an existing Zone, its variables come along
ds.zones[1] = other_zone
removed = ds.zones.pop(0)  # a Zone that can be added to another dataset
del ds.variables["q"]
ds.rename_variable("p", "pressure")
```

Every zone of a dataset holds every variable. A variable created in one zone is
passive in the others, and a variable missing from an added zone is passive in
that zone. The value location of an array is inferred from its size, pass
`value_location` to {meth}`~tecio.Zone.add_variable` when a zone has as many
nodes as cells.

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
ds.branch_connectivity()
```

{meth}`~tecio.Dataset.merge_grids` compares a zone with the earlier zones of its
type and size, cheapest check first: the range of each grid variable, then the
values in the order they are stored. The same unstructured grid can also be
stored with its nodes and cells in another order. Such a classic finite-element
or FEMIXED zone is matched node by node and cell by cell, with
{func}`~tecio.match_nodes` and {func}`~tecio.match_cells`, and its other
variables are put in the order of the zone it then shares from. Pass
`reorder=False` to share only grids stored in the same order.

A zone with no data of its own among the written variables, every variable
passive or shared, is skipped with an {class}`~tecio.EmptyZoneWarning`.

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

A zone that belongs to a dataset is not moved when it is added to another one.
The other dataset gets a zone of its own that references the same arrays, so no
data is copied and values changed in place show in both. Pass `copy=True` to
{meth}`~tecio.Dataset.merge` or {meth}`~tecio.Dataset.add_zone` for independent
arrays.

## Grid, reference variables and reference constants

Tecplot 360 looks for the grid, for the variables that hold quantities such as
pressure, and for constants such as the ratio of specific heats in the
`Common.*` dataset auxiliary data. A dataset keeps them apart from
{attr}`~tecio.Dataset.auxdata`, as variable names and typed values:

```python
ds.set_grid(x="X", y="Y", z="Z")
ds.set_reference_variable(pressure="p", u="U", v="V", w="W")  # names or indices
ds.set_reference_constant(gamma=1.4, reference_pressure=101325.0)

ds.grid  # ("X", "Y", "Z")
ds.reference_variables  # {"u": "U", "v": "V", "w": "W", "pressure": "p"}
ds.reference_constants  # {"gamma": 1.4, "reference_pressure": 101325.0}
ds.zones[0][ds.reference_variables["pressure"]]  # the pressure of a zone
```

A reference variable names the variable that holds a quantity
(`Common.PressureVar`), a reference constant is a value
(`Common.ReferencePressure`). Variables are kept by name, so they follow
renamed, reordered, or removed variables. A file numbers its variables from 1,
the shift from the 0-based indices used here is applied on read and write.

```python
ds = tecio.Dataset("flow.plt", reference=False)  # leave Common.* items unread
ds.write("out.plt", reference=False)  # do not write them
ds.write("out.plt", aux=False)  # no dataset, zone or variable auxiliary data
```

A `Common.*` item of a file that is not a variable number or a value of its
type is left in {attr}`~tecio.Dataset.auxdata` as it is.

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
   find_alias_file
   read_alias_file
```

```{eval-rst}
.. autodata:: tecio.ALIAS_FILE_NAME
```
