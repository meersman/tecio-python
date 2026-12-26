# Vectors and tensors

A Tecplot file holds scalar variables only. A vector or tensor of a
{class}`~tecio.Dataset` is a named group of them, one variable per component.
The variables keep their names and data; the group is variable auxiliary data
on each component, written with the file and read back from it.

## Defining vectors and tensors

{meth}`~tecio.Dataset.set_vector` and {meth}`~tecio.Dataset.set_tensor` take the
component variables in order, or a mapping of component labels to them:

```python
ds.set_vector("Velocity", ["u", "v", "w"])
ds.set_vector("WallShear", {"X": "tau_x", "Y": "tau_y"})
ds.set_tensor("Stress", ["sxx", "syy", "szz", "sxy", "syz", "sxz"])

ds.vectors  # {'Velocity': ('u', 'v', 'w'), 'WallShear': ('tau_x', 'tau_y')}
ds.set_vector("WallShear", None)  # unset; the variables stay
```

{meth}`~tecio.Dataset.guess_vectors` and {meth}`~tecio.Dataset.guess_tensors`
find them by the names of their components instead, and
{meth}`~tecio.Dataset.guess_grid` the coordinates:

```python
ds = tecio.Dataset("export.dat")
ds.guess_grid()  # ('X [m]', 'Y [m]', 'Z [m]')
ds.guess_tensors()  # {'tau': ('tau_xx', 'tau_yy', ...)}
ds.guess_vectors()  # {'Velocity': ('Velocity_X', ...), 'V': ('Vx', 'Vy')}
```

Components are names that differ in a label only: `Velocity_X` (also with
`-`, `.` or a space), `X Velocity`, `Vx` or `xvel`, in any case, a unit in
brackets at the end left out. Coordinates are names like `x`, `xgrid`,
`x_coord` or `CoordinateX`, the spelling that names the most axes winning. The
reference variables `u`, `v`, `w` (`Common.UVar`...) and variables named `u`,
`v`, `w` make a vector too. A guess is checked against the data: coordinates
must be nodal, and the components of a vector all passive or all with data in
each zone, at one value location; a vector that fails is not set, with a
{class}`~tecio.ComponentWarning`. Variables that complete a tensor by name
are not taken for vectors, `sxx`, `sxy`, `sxz` are no vector `sx`.

A vector has 2 or 3 components. A tensor has 3 (2-D symmetric: XX, YY, XY),
4 (2-D: XX, XY, YX, YY), 6 (3-D symmetric, in VTK's order: XX, YY, ZZ, XY, YZ,
XZ) or 9 (3-D, row by row) components, see {data}`tecio.TENSOR_LABELS`. A
variable is a component of one vector or tensor at most.

## In files

Each component variable gets three auxiliary data items:

| Item | Vector | Tensor |
| --- | --- | --- |
| Name | `VectorName = Velocity` | `TensorName = Stress` |
| Component | `VectorComponent = Y` | `TensorComponent = XY` |
| Number of components | `VectorSize = 3` | `TensorSize = 6` |

The component labels say which component a variable is, so a vector survives
renaming and reordering its variables, in tecio and in Tecplot 360, which keeps
the items when it saves a file. A group that lost a component, such as a
variable deleted or left out of a load, is not listed in
{attr}`~tecio.Dataset.vectors`; the size tells a 3-D vector without its Z
component from a 2-D vector. Writing part of a group, `ds.write(path,
variables=...)`, writes its variables as plain scalars and warns with
{class}`~tecio.ComponentWarning`. Files written by other tools without the size
items are read by their labels.

## Working with the values

{meth}`Zone.vector <tecio.Zone.vector>` and {meth}`Zone.tensor
<tecio.Zone.tensor>` return the values in one zone, a {class}`~tecio.Vector` or
{class}`~tecio.Tensor` of the zone's arrays (located arrays, not copies). Their
operations work component by component, so no `(n, 3)` copy of a large field is
made unless `stack()` asks for one, and results keep their value location:

```python
zone = ds.zones[0]
vel = zone.vector("Velocity")
zone["speed"] = vel.magnitude()
zone["u_n"] = vel.dot((0, 0, 1))  # a constant direction works
zone.set_vector("Momentum", vel * zone["rho"])  # new: Momentum_X, _Y, _Z

stress = zone.tensor("Stress")
zone["von_mises"] = stress.von_mises()
zone.set_vector("Traction", stress.dot(normal))
zone.set_tensor("Deviator", stress.deviatoric())
```

| {class}`~tecio.Vector` | {class}`~tecio.Tensor` |
| --- | --- |
| `magnitude()`, `normalized()` | `trace()`, `determinant()`, `invariants()`, `norm()` |
| `dot(other)`, `cross(other)` | `dot(vector or tensor)`, `double_dot(other)` |
| `outer(other)` (a tensor) | `transpose()` / `.T`, `symmetric_part()`, `antisymmetric_part()` |
| `rotate(matrix)` | `rotate(matrix)` (`R · T · Rᵀ`), `deviatoric()`, `von_mises()`, `eigenvalues()` |
| `+`, `-`, `*` and `/` by numbers or arrays | `+`, `-`, `*` and `/` by numbers or arrays |

{meth}`Zone.set_vector <tecio.Zone.set_vector>` assigns the values of an
existing vector, or makes a new one with variables `<name>_X`, `<name>_Y`,
`<name>_Z` (`<name>_XX`, ... for a tensor).

## Surface and curve normals

{meth}`Zone.normals <tecio.Zone.normals>` gives the unit normals of a surface
zone of triangles or quadrilaterals (FE, FEMIXED or a 2-D ORDERED zone), per
cell or per node, or with `area=True` the area vectors, which sum to the area
vector of the surface:

```python
n = zone.normals()  # cell-centered unit normals
force = (zone["p"].as_cell_centered() * zone.normals(area=True)).dot((1, 0, 0))
zone["u_n"] = zone.vector("Velocity").dot(zone.normals("nodal"))
```

The direction follows the corner order by the right-hand rule, for an ORDERED
zone the first grid direction crossed with the second.

A curve in a grid of two coordinates, such as the wall of a 2-D flow (FELINESEG,
FEMIXED of segments, or an ORDERED zone of one dimension), has normals in the
grid's plane: the tangent from node to node turned by 90 degrees, `(t1, -t0)` in
the grid's coordinates, which points out of a curve going counterclockwise
around a body. With `area=True` they are as long as the segments.

The node order may make normals point into the body, and differ from zone to
zone. `toward=` turns each one into the cell of a volume at it, matching the
nodes by their coordinates. The zones given must have cells of one dimension
more, volumes for a surface and 2-D zones for a curve:

```python
n = wall.normals("nodal", toward=ds.zones["fluid"])  # into the flow
```

## Rotating a dataset

{meth}`~tecio.Dataset.rotate` turns the grid about a point, and with it every
vector and tensor. Each array is rotated once, so zones that share a grid or a
vector still share it:

```python
ds.rotate(tecio.rotation_matrix(5, "y"), origin=(0.25, 0, 0))
```

{func}`~tecio.rotation_matrix` makes the matrix from an angle and an axis
(`"x"`, `"y"`, `"z"` or a direction), or a 2-D one without an axis.
{func}`~tecio.euler_matrix` makes it from a sequence of rotations about the
coordinate axes, with the convention of SciPy's `Rotation.from_euler`:
lowercase axes are extrinsic, about the fixed axes in the order given;
uppercase axes are intrinsic, about the axes as the rotations before left them.

```python
tecio.euler_matrix("zyx", [30, 10, 5])  # about z, then fixed y, then fixed x
tecio.euler_matrix("ZYX", [30, 10, 5])  # yaw, pitch, roll: about turned axes
```

`rotate` refuses a matrix that is not a rotation: a reflection would turn
pseudovectors, such as vorticity, the wrong way.

The grid and the vectors need not have the same dimension. A 2-D grid of `x`
and `y` with a 3-D velocity `u`, `v`, `w` is common in CFD: the grid turns in
its plane, about z, and the velocity turns with the 3-D rotation, so `w` stays
as it is. A rotation that would take the grid out of its plane, about x for
example, is refused: add the coordinate first, and the grid is 3-D.

```python
for zone in ds.zones:
    zone["z"] = 0.0
ds.set_grid(x="x", y="y", z="z")
ds.rotate(tecio.rotation_matrix(90, "y"))  # the x-y plane becomes the y-z plane
```

A 2-D vector needs its Z component in the same way, the error says how. A 2-D vector or tensor lies in the plane of a 2-D grid
(the x-z plane for a grid of `x` and `z`), and in the x-y plane of a 3-D grid.

```python
ds.set_grid(x="x", y="y")
ds.set_vector("Velocity", ["u", "v", "w"])
ds.rotate(tecio.rotation_matrix(30, "z"))  # or the 2 x 2 tecio.rotation_matrix(30)
```

The `tecscale --rotate`
console script rotates a file in the same way, zone by zone, with the steps as
flags: `tecscale --rotate -Z 30 -Y 10 -X 5 flow.szplt` is the second rotation
above.

## In ParaView

The ParaView reader gives each vector and tensor as one multi-component array
named after it, with the variable names as its component names; 2-D ones are
padded to 3 or 6/9 components. The writer makes multi-component arrays vectors
and tensors of the file. See {doc}`../plugins/paraview`.
