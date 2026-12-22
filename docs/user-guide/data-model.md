# The data model

A {class}`~tecio.Dataset` represents sampled scalar, vector, and tensor
fields in one, two, or three spatial dimensions. The fields may be
stationary or evolve in time, and the underlying grids may be structured
or unstructured, fixed or moving, and single-block or multiblock.
This model is particularly suited to CFD data, but can also represent
experimental measurements, sampled functions, and other scientific data.

Rather than requiring a common grid, tecio organizes data into *zones*.
A zone represents a collection of values on one topology. Its meaning
depends on the data and metadata: it can represent a block of a mesh,
a boundary, a solution at one time, or an individual curve in a line
plot. A dataset can contain any mixture of these zones.

## Objects and relationships

A dataset defines an ordered list of variable names and holds its
collection of zones, title, file type, auxiliary data, and reference
quantities. Each zone holds its own topology, time information, and
variable objects. A variable represents the values of a scalar
quantity or field component at one location in one zone.

```{figure} ../_static/dataset/data-model.svg
:alt: A dataset owns variable names and two zones. Heat flux is passive in the interior zone and active in the wall zone.
:class: dark-light tecio-diagram
:width: 100%

The dataset-wide variable schema and the zone-local data are separate.
Each zone has the same variable slots, but a slot may be passive.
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
ds.variable_names  # global variable names
zone = ds.zones["wall"]  # one Zone
var = zone.variables["qdot"]  # one Variable
values = zone["qdot"]  # the data, if present
```

Zero-based integer indices are also supported. Zone and variable
objects retain links to their parents. Variable-level auxiliary data is
associated with the dataset-wide variable name. See {doc}`metadata` for a
map of dataset, variable, and zone metadata, including grid assignments and
reference quantities.

## Combining zones

A multiblock mesh may be represented by one zone per block. For a
transient multiblock solution, a zone represents one block at one time;
zones belonging to the same physical block are associated using their
strand ID. Static geometry can coexist with transient fields, and
different zones may have different topologies and resolutions.
{attr}`~tecio.Dataset.solution_times` lists the times of the transient zones;
static zones have strand ID 0.

```{figure} ../_static/dataset/zone-collection.svg
:alt: Four zones in a single dataset, including a volume, a wall, a line and a later volume solution.
:class: dark-light tecio-diagram
:width: 100%

Different topologies, resolutions, and times can coexist in one dataset.
```

For more on time-dependent solutions and shared grid data, see
{doc}`sharing`.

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

Each Tecplot variable stores one scalar field or field component.
A velocity vector can be represented by the variables `u`, `v`, and
`w`, and a stress tensor by variables for its independent components.
Reference metadata can identify quantities such as the velocity
components. There is no separate vector or tensor component axis in
the variable model; numerical operations on the components are performed
with NumPy.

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
