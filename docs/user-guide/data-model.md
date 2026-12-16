# The data model

Tecplot organizes scientific data into a collection of *zones*. Depending on
the application, a zone can describe a block of a structured or unstructured
mesh, a boundary surface, a line of sampled data, or the solution at one
instant in time. The {class}`~tecio.Dataset` class preserves this model in
memory rather than imposing a single rectangular array on the data.

## Objects and relationships

A dataset has a title, a file type, an ordered list of variable names,
and a collection of zones. It also holds auxiliary data and reference
quantities. A zone holds its own topology, time information, and variable
objects. A variable describes an array at one location in one zone.

```{figure} ../_static/dataset/data-model.svg
:alt: A dataset owns variable names and two zones. Heat flux is passive in the interior zone and active in the wall zone.
:class: dark-light tecio-diagram
:width: 100%

The dataset-wide variable schema and the zone-local data are separate.
An auxiliary-data mapping may be associated with the dataset, a zone,
or a variable name.
```

| Object | Responsibility |
|---|---|
| {class}`~tecio.Dataset` | Variable names, zones, global metadata, grid and reference information |
| {class}`~tecio.Zone` | Topology, dimensions or connectivity, zone metadata, time, and variables |
| {class}`~tecio.Variable` | Values, value location, dtype, and passive or shared state in one zone |
| {class}`~tecio.AuxData` | Dict-like auxiliary data stored as strings |
| {class}`~tecio.Located` | NumPy view providing the location of the values |
| {class}`~tecio.PassiveVariable` | Represents a variable with no values in a zone |

For a CFD solution, a pressure field may be present on both the interior
and wall zones, whereas a wall heat-flux field may be absent from the
interior zone. Both names occur in the dataset's variable list. The interior
zone has a passive heat-flux variable; its absence does not require a dummy
array or a separate schema.

```python
ds.variable_names               # global variable names
zone = ds.zones["wall"]          # one Zone
var = zone.variables["qdot"]    # one Variable
values = zone["qdot"]           # the data, if present
```

Zero-based integer indices are also supported. Zone and variable
objects retain links to their parents. Variable-level auxiliary data is
associated with the dataset-wide variable name.

## Topology and physical coordinates

Ordered zones have a logical grid described by three nodal counts
`(I, J, K)`. In memory, the rank of their arrays follows the active
nodal axes. Finite-element zones have a collection of nodes and elements
with explicit connectivity. Their arrays are one-dimensional, regardless
of the physical dimension of the grid.

Coordinates are ordinary nodal variables. A two-dimensional surface can
be embedded in three-dimensional physical space: its cell dimension is two,
but it may have three coordinate variables. The `cell_dimension`
property describes topology, not the dimension of the ambient coordinate
system. A dataset may contain zones of multiple topologies and dimensions.

```{figure} ../_static/dataset/topology.svg
:alt: A structured grid uses logical I and J indices; an unstructured triangular mesh uses explicit connectivity.
:class: dark-light tecio-diagram
:width: 100%

Ordered and finite-element zones represent topology differently.
```

Identify coordinates with {meth}`~tecio.Dataset.set_grid`, for example
`ds.set_grid(x="X", y="Y", z="Z")`. This does not generate connectivity or
transform the data; it gives the array names their coordinate meaning.

## Value locations

The arrays belonging to one zone need not all have the same shape. Nodal
values are associated with nodes and cell-centered values with elements.
For an ordered plane of four by three nodes, a nodal variable has shape
`(4, 3)` and a cell-centered variable has shape `(3, 2)`. For a triangular
surface of four nodes and two triangles, the respective shapes are
`(4,)` and `(2,)`.

A velocity vector, for example, is typically represented by three scalar
variables. Their association with a physical vector can be described
through the reference metadata; there is no separate component axis
required by the Tecplot variable model.

## Life cycle of a zone

A zone can be filled incrementally. The distinction between a zone whose
shape is known and a zone that is ready to write is important:

- **Uninitialized:** an ordered zone does not yet have nodal dimensions.
  Deferred cell-centered arrays and scalar values can be supplied, but
  their arrays cannot be read until the dimensions are known.
- **Initialized:** the ordered dimensions or finite-element counts are
  known, so variable arrays have well-defined shapes. A finite-element
  zone created from counts may still lack connectivity.
- **Writable:** the selected zones and variables satisfy the checks for a
  particular file format, including the required grid data and connectivity.

```{figure} ../_static/dataset/zone-state.svg
:alt: A diagram of uninitialized, initialized, and writable zones with transition requirements.
:class: dark-light tecio-diagram
:width: 100%

Shape initialization and validation are separate operations.
```

Writable is a validation outcome, not an additional class or a permanent
state. Edits and selection can change whether a dataset is writable.
See {doc}`creating` and {doc}`io` for the exact rules. For a comparison
with other scientific data models, see {doc}`comparison`.
