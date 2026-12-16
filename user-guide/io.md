# Reading, validating and writing

## Choosing between in-memory and file-oriented access

{class}`~tecio.Dataset` loads selected data into memory, allowing repeated
calculations, changes to arrays and metadata, and writing to another file.
The file readers and writers provided by {func}`tecio.open` remain
appropriate for sequential operations, inspecting metadata, and
processing files too large to hold in memory. In particular, the SZL reader
can defer loading individual variable arrays; the memory behavior of other
formats differs (see {doc}`../api/readers`).

```python
import tecio

ds = tecio.Dataset("flow.szplt", grid=["X", "Y", "Z"])
subset = tecio.Dataset("flow.szplt", zones=[0, 2], variables=["X", "Y", "Z", "p"])
ds.write("flow.plt")
```

A dataset constructed from a filename does not require that caller code
keep a file reader open. For large multiblock or transient data, specify
only the zones and variables you need at load time.

## Formats and numerical representation

The extension selects the writer. Not every zone type has an equivalent
representation in every format.

| Format | Classic ordered and FE | FEMIXED | Polygon/polyhedron |
|---|---|---|---|
| SZL (`.szplt`) | Yes | Yes | No |
| PLT (`.plt`) | Yes | No | Yes |
| DAT (`.dat`) | Yes | No | Yes |

Binary file support depends on the capabilities of the installed TecIO
library. See {doc}`../installation` and {doc}`../api/writers` for details.

Integer values must fit the stored representation. SZL supports specific
integer types; DAT writes integers as text. In PLT, an integer stored as a
single-precision float is guaranteed to be exact through $2^{24}$,
and a double through $2^{53}$ (in absolute value). Validate using the
intended output format and precision.

## Validating

`validate()` checks consistency and can optionally check writability. It has the same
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
the same zones and variables and with the grid variables added the same way, so the preflight checks use the same criteria:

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

{meth}`~tecio.Dataset.write` makes this check, with the format of the file, before creating the output file. Passing validation does not guarantee
successful I/O, available filesystem space, or support in the installed binary.

## Conditions for writing

A zone with active data must be initialized and contain the required nodal
variables (including shared nodal data): at least as many as its cell
dimension and at least one. A SOLUTION file is an exception: its
coordinates are in the corresponding GRID file. This numerical count does
not prove that the variables are physical coordinates; use
`ds.set_grid(...)` to identify them explicitly.

A variable passive in every zone is permitted. A zone with no data of its
own among the variables being written (all passive or shared) cannot be
written by this interface; `skip_empty_zones=True` skips it with
{class}`~tecio.EmptyZoneWarning`.

## Writing grid and solution files

The grid variables of {meth}`~tecio.Dataset.set_grid` are added to a file in
front of the others when a variable that is not part of the grid is written, so
it can be plotted. `grid=False` writes only what was asked for. A path writes
the grid to a GRID file and everything else to a SOLUTION file:

```python
ds.write("flow.szplt", variables=["p"])  # grid added: x, y, z, p
# grid=False prevents automatic inclusion of coordinates.
# The remaining variables must still meet the nodal count requirement.
ds.write("flow.szplt", grid="grid.szplt")  # GRID file and SOLUTION file
wing = ds.select(zones=["wing"], variables=["x", "y", "z", "p"])  # no copy
tecio.load_tecplot(["grid.szplt", "flow.szplt"])  # read both
```

Only a dataset with its grid set writes a GRID and a SOLUTION file in one call.
A SOLUTION file needs no nodal variable, so cell-centered solution
fields can be stored separately from the nodal coordinates. Both
files are checked before writing; temporary files are staged before
replacing their targets, with rollback on replacement errors. This is
not a crash-atomic transaction across two filesystem paths.
The writers write one file each, so a GRID and a SOLUTION file made by hand are
two separate `tecio.open(..., "w", file_type=...)` calls. Writing an SZL SOLUTION file through the paired Dataset interface keeps its GRID writer open until both are complete.

`write(..., strict=True)` treats user warnings during writing as
exceptions. A warning during staging prevents replacement of the target
file(s). Strict mode does not constitute a physical mesh-quality audit.
Because the warning filter is process-wide, avoid concurrent writes using
strict mode.

A GRID file has as many zones as its SOLUTION file. Zones that share the grid, as in
a transient solution, cannot share it across the two files, so the grid is written
once for each zone and a {class}`~tecio.SharingWarning` says so. A zone that has
solution data but no grid data cannot be written. Loading the two files together
joins them zone by zone, and zones whose grid is equal share it again:

```python
back = tecio.Dataset(["grid.szplt", "flow.szplt"])  # the zones of both, one for one
```

The following complete example writes a thin ordered plane with a
cell-centered solution variable, then reads the two files as one
dataset:

```{literalinclude} ../_examples/split_solution.py
:language: python
:lines: 3-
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

## Validation is not a mesh-quality audit

The structural checks do not establish that the data constitute a
physically meaningful CFD solution. In particular, topology validity
does not imply positive cell Jacobians, correct boundary normals, valid
fluid thermodynamic states, or conservative field transfers. These are
responsibilities of the numerical workflow.
