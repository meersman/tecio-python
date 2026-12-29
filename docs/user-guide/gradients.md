# Gradients

{meth}`Zone.gradient <tecio.Zone.gradient>` differentiates a variable or a
vector over the cells of a zone. A scalar gives a {class}`~tecio.Vector`, a
vector a {class}`~tecio.Tensor` with `T["XY"]` the derivative of the X
component along y, the order of VTK and PyVista. The result is at the location
of the values, nodal or cell-centered. {meth}`Dataset.gradient
<tecio.Dataset.gradient>` stores it in every zone as a vector or tensor of the
dataset, like PyVista's `compute_derivative` adds arrays to a mesh:

```python
ds.gradient("p")  # the vector "grad_p"
ds.gradient("Velocity", name="grad_U")  # a tensor, grad_U_XX ... grad_U_ZZ
grad = ds.zones[0].tensor("grad_U")

grad = zone.gradient("Velocity")  # or zone by zone, without storing it
zone.set_vector("grad_p", zone.gradient("p", method="green-gauss"))
```

## Derived quantities

The usual flow quantities follow from the tensor's operations:

```python
grad = zone.gradient("Velocity")
zone["divergence"] = grad.trace()
strain = grad.symmetric_part()
rotation = grad.antisymmetric_part()
zone["Q"] = 0.5 * (rotation.double_dot(rotation) - strain.double_dot(strain))
zone.set_vector(
    "vorticity",
    [grad["ZY"] - grad["YZ"], grad["XZ"] - grad["ZX"], grad["YX"] - grad["XY"]],
)
```

A directional derivative is the gradient dotted with the direction, a constant
or a vector field, so any direction works: along an axis, a wall normal, the
local flow direction.

```python
grad_p = zone.gradient("p")
zone["dp_dx"] = grad_p.dot((1, 0, 0))
zone["dp_ds"] = grad_p.dot(zone.vector("Velocity").normalized())
```

## Methods

`method=` chooses how the derivatives are found. Every method works on every
zone type, except as noted.

| Method | Values | How | Exact for a linear field |
| --- | --- | --- | --- |
| `"differences"` | ORDERED zones | second-order differences along the grid lines ({func}`numpy.gradient`), with the grid metrics | yes; also a quadratic on a uniform grid |
| `"element"` | nodal, cell | a linear fit to the corners of each cell, averaged over the cells around each node | nodal values; cell-centered values are averaged to the nodes first, which is not |
| `"least-squares"` | nodal, cell | a linear fit about each point to its neighbors, weighted by `1/d²` | yes, also at boundaries |
| `"green-gauss"` | cell | `(1/V) Σ φ_f A_f` over the faces of each cell | only with planar faces met at their centroids by the line between neighbor centroids |

The default, `"auto"`, takes `"differences"` for ORDERED zones and, for other
zones, `"element"` for nodal and `"least-squares"` for cell-centered values.
Cell-centered values of an ORDERED zone with fewer than two cells along a grid
direction cannot be differenced and use `"least-squares"`.

**Differences** are the gradient of structured solvers and post-processors:
second order inside the grid and at its ends.

**Element** is the gradient of most visualization tools. On triangles and
tetrahedra it is exactly ParaView's Gradient filter (`vtkGradientFilter`); on
quadrilaterals and bricks VTK differentiates the cell's bilinear or trilinear
interpolation at each corner instead, which agrees for parallelograms and
parallelepipeds but not on distorted cells.

**Least squares** fits a linear function about each point to its neighbors:
for nodal values, the nodes that share a cell with the node; for cell-centered
values, the cells that share a node with the cell, at their centroids. Each
neighbor is weighted by the inverse square of its distance, so stretched cells
do not dominate the fit. It is exact for a linear field everywhere, also at
boundaries where a cell has few neighbors across faces, and is the default for
cell-centered data.

**Green-Gauss** is the gradient of a cell-centered finite-volume solver: the
divergence theorem over each cell, the value on each face times its outward
area vector, summed and divided by the cell's volume. The value on a face
between two cells is interpolated between their centroids, weighted by their
distances from the face along its normal; on a face with no cell behind it,
the cell's value is extrapolated to the face with its least-squares gradient.
On rectilinear grids of bricks, uniform or stretched, it is exact for a linear
field. On tetrahedra and skewed cells, the line between two centroids misses
the face's centroid, and a warped face is not summed exactly by one value at
one centroid: the gradient is not exact, even for a linear field. On
tetrahedra the error does not shrink as the cells do, which is why solvers often correct it for
skewness or prefer least squares. Compare it with the solver's own gradient
before relying on it: a solver uses its boundary conditions on the boundary
faces, which a solution file seldom holds.

## Where the values are

Cell-centered values are taken at the centroids of the cells, where a
finite-volume solver's cell averages of a linear field are exact. The centroid
and volume of each cell come from its faces, each split into triangles about
the mean of its nodes, and the tetrahedra from these to the mean of the cell's
nodes. Cells given with repeated nodes, such as tetrahedra as bricks, and cells
in the mirrored node order are handled.

A surface, such as a wall in 3-D, gives the gradient in its tangent plane: the
derivative along the normal is not in the data. A curve gives it along its
tangent. A grid of two coordinates gives 2-D gradients, along them.

## Zones, boundaries and missing values

Each zone is differentiated on its own: a face between two zones is a boundary
face, and the gradients of the cells or nodes along it use only their own
zone. A value that is not finite, as in a blanked cell, makes the gradients
that use it NaN, those of its neighbors included. Transient zones are each
differentiated at their own time.

The result is always `float64`. Coordinates are taken relative to the first
node of the zone, so single-precision grids far from the origin keep their
spacing.
