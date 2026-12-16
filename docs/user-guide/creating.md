# Creating and modifying datasets

A dataset can be constructed incrementally or populated in one operation.
This is useful when a mesh is available before a solution, or when several
independent calculations are to be assembled into a single file.

The examples in this chapter use

```python
import numpy as np
import tecio

ds = tecio.Dataset(title="Flow field")
```

For the special case of a single ordered zone, a mapping is sufficient:

```python
x = np.linspace(0.0, 1.0, 50)
line = tecio.Dataset({"x": x, "f": np.sin(2 * np.pi * x)})
line.set_grid(x="x")
```

{meth}`~tecio.Dataset.from_dict` additionally accepts zone options, such
as connectivity, and {meth}`~tecio.Dataset.from_dataframe` uses the numeric
columns of a pandas or Polars DataFrame as variables. Non-numeric columns
are omitted with a warning. Neither library is required by tecio.

## Adding variables and zones

An ordered zone can be created from nodal arrays:

```python
x, y = np.meshgrid(np.arange(4.), np.arange(3.), indexing="ij")
zone = ds.create_ordered_zone(data={"x": x, "y": y})
```

Add a cell-centered pressure field separately:

```python
zone.add_variable("p", np.ones((3, 2)), location="cell")
```

Each variable name has an entry in every zone. A new variable is passive in
the other zones; a variable missing from an added zone is passive in that
zone. A scalar fills the appropriate shape (nodal by default, or the
location of an existing variable).

Use `zone.add_variable(name, values, location=...)` for a new variable
when its location is not unambiguous. Use `zone[name] = values` to
replace existing values. A replacement retains the existing location
unless the supplied data explicitly carries another one.

Use {meth}`~tecio.Dataset.rename_variable` and
{meth}`~tecio.Dataset.delete_variables` to modify the schema.
{meth}`~tecio.Dataset.add_zone` adds existing zones; the zone
collection also supports insertion, replacement and removal.

## Choosing a zone type

The four creation methods share keyword-only arguments for the zone
title, variable data, value locations, time, strand ID and auxiliary data.
The topology arguments distinguish them:

| Method | Topology arguments |
| --- | --- |
| {meth}`~tecio.Dataset.create_ordered_zone` | `dimensions` |
| {meth}`~tecio.Dataset.create_fe_zone` | `zone_type`, `node_map`, node and element counts, face neighbors |
| {meth}`~tecio.Dataset.create_femixed_zone` | `cell_shapes`, `node_maps`, node and element counts |
| {meth}`~tecio.Dataset.create_poly_zone` | `zone_type`, face connectivity, node/element/face counts |

The zone type for classic finite-element and polytope zones must be
specified explicitly. The number of nodes per element cannot determine the
type: a quadrilateral and a tetrahedron each contain four nodes.

A finite-element zone can be constructed with connectivity immediately, or
with counts first and connectivity later. The counts establish the shapes of
the variable arrays. Until the connectivity is provided, data can be assigned
but operations that require the mesh cannot proceed.

For example, establish the number of nodes and elements before assigning
connectivity:

```python
triangle = ds.create_fe_zone(
    zone_type="FETRIANGLE", num_nodes=4, num_elements=2
)
```

For FEMIXED zones, use {meth}`~tecio.Zone.set_sections` to assign cell
sections. For polygon or polyhedron zones, use {meth}`~tecio.Zone.set_faces`.
{meth}`~tecio.Zone.share_connectivity` uses the connectivity of another
zone of the same type and counts.

## Ordered zone shapes

The dimensions of an ordered zone are the nodal counts
$(N_I,N_J,N_K)$. An axis is active when its nodal count is greater than one.
Let $A$ be the ordered set of active axes; a single-node zone uses the
I axis by convention. Then the nodal and cell-centered shapes are

$$
S_n = (N_a)_{a\in A}, \qquad
S_c = (\max(N_a-1, 1))_{a\in A}.
$$

{attr}`~tecio.Zone.dimensions` exposes all three nodal counts,
{attr}`~tecio.Zone.active_axes` exposes the active axis indices, and
{attr}`~tecio.Zone.shape` and {attr}`~tecio.Zone.cell_shape` give the array
shapes at each location.

```python
zone = ds.create_ordered_zone(dimensions=(4, 3))
zone.shape, zone.cell_shape  # (4, 3), (3, 2)
```

Data may be supplied with the natural shape, the corresponding
three-dimensional padded shape, or as a flat array. Flat arrays are
reshaped in Fortran order: the first logical index varies fastest, as in
Tecplot files. An array that already has the correct multidimensional
shape is not transposed to change its memory layout. Supply the location
explicitly if the shape fits both locations.

The dimensions of a zone come from its first nodal array, or from
{meth}`~tecio.Zone.initialize`. Until then the zone is uninitialized: scalars,
cell centered arrays and passive variables are held as given, the arrays cannot be
read or written, and nothing can be shared from the zone. Assigning the first
nodal array checks everything held against the new dimensions, and changes
nothing if any of it does not fit.

```python
zone = ds.create_ordered_zone()
zone.add_variable("p", np.ones((3, 2)), location="cell")
zone.initialize((4, 3))
```

To share an ordered variable, zones must have identical nodal
dimensions, not merely compatible array shapes. For example, `(4, 2, 1)`
is distinct from `(4, 1, 2)`. An uninitialized destination zone can acquire
its dimensions and value location from an initialized source variable.
A plain array held by another zone is recognized as shared by identity
within the same dataset. These checks establish shape compatibility;
they do not establish equivalence of the physical grids.

When a zone is constructed from arrays with different shapes, tecio
infers the locations when there is a unique consistent interpretation.
Known coordinate variables and explicitly nodal arrays establish the
dimensions. An array matching only the cell shape is cell-centered.

Compatible NumPy arrays can be stored without copying; normalization
or dtype conversion may allocate a new array. Do not change the shape or
dtype of a stored array in place. Use a replacement array and
{meth}`~tecio.Dataset.validate` to check consistency.

{meth}`~tecio.Dataset.set_passive`, {meth}`~tecio.Zone.set_passive` and
{meth}`~tecio.Variable.set_passive` remove data without deleting the variable name. Assignment of `None`
is not supported; use these methods instead. Omitting values from
`add_variable` declares a passive variable.

## A thin ordered zone

The active axes are determined from the **nodal dimensions**, not from the
shape of a cell-centered variable. For example, on a zone with dimensions
`(4, 2, 1)`, there are three cells along I and one along J. The cell array
has shape `(3, 1)`, not `(3,)`. A singleton cell axis is meaningful and
must not be removed by a general `np.squeeze`.

```{figure} ../_static/dataset/ordered-shapes.svg
:alt: Ordered line, thin ordered plane, and ordered plane, showing their nodal and cell-centered shapes.
:class: dark-light tecio-diagram
:width: 100%

The shape of a cell-centered array retains every active nodal axis, including
an axis containing exactly one cell.
```

| Nodal dimensions | Active axes | Nodal shape | Cell shape |
|---|---|---|---|
| `(1, 1, 1)` | `(0,)` | `(1,)` | `(1,)` |
| `(4, 1, 1)` | `(0,)` | `(4,)` | `(3,)` |
| `(4, 2, 1)` | `(0, 1)` | `(4, 2)` | `(3, 1)` |
| `(4, 1, 2)` | `(0, 2)` | `(4, 2)` | `(3, 1)` |
| `(4, 3, 2)` | `(0, 1, 2)` | `(4, 3, 2)` | `(3, 2, 1)` |

When inferring dimensions, a nodal array with shape `(3, 1, 1)`
defines a line and is exposed as `(3,)`. The same padded shape for
cell-centered data does not distinguish a line from a thin plane or
volume. Mark the data as cell-centered, and supply the nodal dimensions
explicitly or add nodal coordinates before accessing it.

## Finite-element data

For finite-element zones, the topology is supplied explicitly. Variables
are one-dimensional: `(num_nodes,)` at the nodes or `(num_elements,)`
at the cells, irrespective of the spatial dimension. The connectivity
specifies how node indices form cells. A triangular surface embedded in
three-dimensional space, for example, remains a two-dimensional
cell topology with three coordinate arrays.

```python
surface = ds.create_fe_zone(
    zone_type="FETRIANGLE",
    node_map=[[0, 1, 2], [0, 2, 3]],
    num_nodes=4,
)
```

The `node_map` uses zero-based indices. For an illustration of the
classic finite-element cell types, see {doc}`../api/writer-examples`.

### Mixed-element and face-based zones

A FEMIXED zone can contain multiple element shapes in sections of one
zone. Polygonal and polyhedral zones instead describe connectivity
through faces. For both, variable arrays follow the supplied topology.

See {meth}`~tecio.Dataset.create_femixed_zone` and
{meth}`~tecio.Dataset.create_poly_zone` for the connectivity conventions,
and {doc}`../examples/mesh-types` for a complete example.

## Checking the result

An initialized zone is not necessarily writable. For example, an
initialized finite-element zone may still be missing connectivity.
Use {meth}`~tecio.Dataset.validate` before export; the
{doc}`io` chapter describes the distinction.
