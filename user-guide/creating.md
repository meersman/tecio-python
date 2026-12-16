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

A two-dimensional ordered zone can be assembled from arrays of nodal
coordinates and solution values. The following example also creates a
cell-centered scalar field:

```python
x, y = np.meshgrid(np.arange(4.), np.arange(3.), indexing="ij")
p = 101325.0 + 100.0 * x
zone = ds.create_ordered_zone(title="plate", data={"x": x, "y": y, "p": p})
ds.set_grid(x="x", y="y")

zone["q"] = np.hypot(x, y)  # create a new nodal variable
zone["q"] = 0.0             # replace existing values with a constant
zone.add_variable("c", 2.0, location="cell")
zone.set_passive("q")        # remove the values, retaining the variable name
```

Each variable name has an entry in every zone. A new variable is passive in
the other zones; a variable missing from an added zone is passive in that
zone. A scalar fills the appropriate shape (nodal by default, or the
location of an existing variable).

Use `zone.add_variable(name, values, location=...)` for a new variable
when its location is not unambiguous. Use `zone[name] = values` to
replace existing values. A replacement retains the existing location
unless the supplied data explicitly carries another one.

Zone and variable names can be edited through the containers or named
dataset methods:

```python
ds.rename_variable("p", "pressure")
ds.delete_variables(["q"])
zone.title = "surface"
```

{meth}`~tecio.Dataset.add_zone` and `ds.zones.append(other_zone)` add an
existing zone, including its variables. Zone insertion, replacement and
removal are also supported through the zone collection; see
{class}`~tecio.ZoneList`.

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

```python
mesh = tecio.Dataset()
triangle = mesh.create_fe_zone(
    zone_type="FETRIANGLE", num_nodes=4, num_elements=2
)
triangle["x"] = np.array([0., 1., 1., 0.])
triangle["y"] = np.array([0., 0., 1., 1.])
triangle["c"] = np.array([1., 2.])  # cell-centered, two elements
assert triangle.node_map is None
triangle.node_map = np.array([[0, 1, 2], [0, 2, 3]])
mesh.set_grid(x="x", y="y")
mesh.validate()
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
zone = ds.create_ordered_zone(title="plate", dimensions=(4, 3))
zone.shape, zone.cell_shape  # (4, 3), (3, 2)
zone["p"] = np.ones((4, 3, 1))  # padded input is accepted, stored as (4, 3)
zone["c"] = np.ones(6)  # a flat array fills the cells in Fortran order
# zone["x"] = np.ones((3, 4))  # ValueError: incompatible shape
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
zone = ds.create_ordered_zone(title="later")  # no dimensions yet
zone.add_variable("t", 300.0)  # held until the dimensions are known
zone.add_variable("c", np.ones((3, 2)), location="cell")
zone.is_initialized  # False
zone.initialize((4, 3))  # or assign a nodal array
zone["t"].shape  # (4, 3)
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

```python
p_cell = np.ones((3, 2))
data = {"x": x, "y": y, "p": p_cell}
ds.create_ordered_zone(data=data)  # infer p as cell-centered
ds.create_ordered_zone(data=data, locations={"p": "cell"})
```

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
mesh = tecio.Dataset(title="Triangular surface")
surface = mesh.create_fe_zone(
    zone_type="FETRIANGLE",
    title="wall",
    node_map=[[0, 1, 2], [0, 2, 3]],
    data={
        "x": np.array([0., 1., 1., 0.]),
        "y": np.array([0., 0., 1., 1.]),
        "z": np.zeros(4),
        "qdot": np.array([200., 220.]),
    },
    locations={"qdot": "cell"},
)
mesh.set_grid(x="x", y="y", z="z")
assert surface.shape == (4,)
assert surface.cell_shape == (2,)
```

The `node_map` uses zero-based indices. For an illustration of the
classic finite-element cell types, see {ref}`qs-examples` in the quickstart.

### Mixed-element and face-based zones

A FEMIXED zone can contain more than one element shape in a single zone.
Here a quadrilateral and a triangle form two sections of one surface.
The pressure array follows the section order: one value for the
quadrilateral followed by one for the triangle.

```{literalinclude} ../_examples/mesh_types.py
:language: python
:lines: 3-20
```

Polygonal and polyhedral zones use face connectivity. A polygonal face
is an edge; a polyhedral face is a polygon. The left and right element
arrays identify the cells adjacent to each face (the sentinel `-1`
indicates no adjacent element). The example below has six exterior
edges and one interior edge. In this example, the interior face is the
last pair of node indices, `(1, 4)`, joining nodes on the shared edge.

```{literalinclude} ../_examples/mesh_types.py
:language: python
:lines: 22-
```

For a polyhedron, also supply `face_node_counts` to specify the number
of nodes in each face. See {meth}`~tecio.Dataset.create_poly_zone`
for the boundary-connection arguments and the conventions for index
arrays. The file-format restrictions for both topology types are
listed in {doc}`io`.

## Checking the result

An initialized zone is not necessarily writable. For example, an
initialized finite-element zone may still be missing connectivity.
Use {meth}`~tecio.Dataset.validate` before export; the
{doc}`io` chapter describes the distinction.
