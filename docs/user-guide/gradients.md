# Gradients

{meth}`Zone.gradient <tecio.Zone.gradient>` estimates the gradient of a
variable or a vector over the cells of a zone. A scalar gives a {class}`~tecio.Vector`, a
vector a {class}`~tecio.Tensor` with `T["XY"]` the derivative of the X
component along y, the order of VTK and PyVista. The result is at the location
of the values, nodal or cell-centered. {meth}`Dataset.gradient
<tecio.Dataset.gradient>` stores it in every zone as a vector or tensor of the
dataset, like PyVista's `compute_derivative` adds arrays to a mesh.

Like VTK's gradient filter behind `compute_derivative`, these are estimates
reconstructed from the stored values and the grid. They are not the gradients
the solver that wrote the data used: a finite-volume or finite-element solver
has its own stencils, weights, limiters and locations, and where the cells
resolve the field poorly, as across thin, curved boundary-layer cells, the
methods here differ from each other and from the solver's.

```python
ds.gradient("p")  # the vector "grad_p"
ds.gradient("Velocity", name="grad_U")  # a tensor, grad_U_XX ... grad_U_ZZ
grad = ds.zones[0].tensor("grad_U")
ds.gradient("p", overwrite=True)  # replace "grad_p" after the data changed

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
| `"least-squares"` | nodal, cell | a linear fit about each point to its neighbors, each squared residual weighted by `1/d²` (inverse-distance weighting) | yes, also at boundaries |
| `"green-gauss"` | cell | `(1/V) Σ φ_f A_f` over the faces of each cell | only with planar faces met at their centroids by the line between neighbor centroids |
| `"green-gauss-corrected"` | cell | as `"green-gauss"`, each face value corrected to the face's centroid, warped faces summed over their triangles | yes, on volume cells of any shape and planar surfaces |

The default, `"auto"`, takes `"differences"` for ORDERED zones and, for other
zones, `"element"` for nodal and `"least-squares"` for cell-centered values.
Being exact for a linear field is necessary, not sufficient: it says nothing of
how a method does on a curved field across thin, curved cells, where plain
`"green-gauss"`, not exact for a linear field, can do better than a method that
is.
Cell-centered values of an ORDERED zone with fewer than two cells along a grid
direction cannot be differenced and use `"least-squares"`.

**Differences** are the gradient of structured solvers and post-processors:
second order inside the grid and at its ends. Where a grid clusters so much
toward an end that the one-sided second-order metric turns back, as `x = i²`,
that end is differenced to first order.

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
tetrahedra the error does not shrink as the cells do, which is why solvers
often correct it for skewness or prefer least squares.

**Corrected Green-Gauss** is that skewness correction. The line between the
centroids of two neighbors meets their face at a point `x_i = (1−t) x_P + t x_N`;
the value interpolated there is moved to the face's centroid `x_f` with the
two cells' least-squares gradients, interpolated alike:

```text
φ_f = (1−t) φ_P + t φ_N + [(1−t) ∇φ_P + t ∇φ_N] · (x_f − x_i)
```

A warped face, whose triangles do not share one normal, is not summed exactly
by one value at one centroid; the correction spreads the face value over the
triangles `t` of the face with the same interpolated gradient,
`Σ_t [∇φ_f · (x_t − x_f)] A_t`, zero for a planar face. With both, the
method is exact for a linear field on volume cells of any shape, tetrahedra,
skewed cells and warped faces included, and on planar surfaces, wherever
every cell has neighbors along each direction for its least-squares fit; it
equals `"green-gauss"` on rectilinear grids. On a surface, the cell across an
edge is unfolded about the edge into the cell's plane for the correction, and
each cell's gradient is taken in its own plane, so the two cells of an edge
agree on its value however the surface bends. A curved surface is not exact:
a linear field of space is not linear along it, and every method has
discretization error there. It need not shrink as the cells do: plain
`"green-gauss"` on a cylinder of quadrilaterals keeps an error of fixed size
as the cells get smaller. Compare either with the solver's own gradient before relying on it:
a solver uses its boundary conditions on the boundary faces, which a solution
file seldom holds.

## Where the values are

Cell-centered values are taken at the centroids of the cells, where a
finite-volume solver's cell averages of a linear field are exact. The centroid
and volume of each cell come from its faces, each split into triangles about
the mean of its nodes, and the tetrahedra from these to the mean of the cell's
nodes. Cells given with repeated nodes, such as tetrahedra as bricks, and cells
in the mirrored node order are handled.

A surface, such as a wall in 3-D, gives the gradient in its tangent plane: the
derivative along the normal is not in the data. A curve gives it along its
tangent. Each cell uses its own plane or line; each node the plane or line of
the cells around it, weighted by their areas or lengths, so on a curved surface
the result has no component along the normal at any point. A grid of two
coordinates gives 2-D gradients, along them.

Green-Gauss on a curved surface interpolates each edge value by the distances
of the two cells from the edge, each within its own plane, and corrects for
skewness with the neighbor unfolded about the edge into the cell's plane, so
the two cells of an edge agree on its value even where the surface folds.

## Stretched cells and missing directions

Every fit is solved by singular value decomposition of its weighted
displacements, not by normal equations, so the derivative across cells a
million times thinner than they are long keeps its precision. A point whose
neighbors span fewer directions than its cells (a volume one cell thick, a
cell with no neighbor) cannot have its gradient found: it is NaN, with a
warning that counts such points, never a zero derivative in the missing
direction.

On an ORDERED grid, two nodes on top of each other along a grid line (a step of
no length beside one that has length) have values that need not agree, so the
points next to the step get NaN with the same warning; the ends of the grid
line, where a first-order difference does not cross the step, keep theirs.
Differences along the grid lines are taken between neighbors first, so neither
large coordinates nor large values lose precision at the ends.

(gradients-wall-normal)=
## Wall-normal profiles

Near a wall the cells of a boundary layer are thin, stretched along the wall,
and follow its curvature, and that is where the methods part. Mavriplis
(*Revisiting the Least-squares Procedure for Gradient Reconstruction on
Unstructured Meshes*, NASA/CR-2003-212683, 2003) shows that a least-squares fit
that weights every neighbor alike underestimates the wall-normal derivative by
up to an order of magnitude once the normal spacing `h` falls below about
`s²/2R`, with `s` the spacing along a wall of radius `R`: the neighbors along
the wall sit off the tangent plane by more than the neighbors across it are
away. Weighting each squared residual by `1/d²`, as `"least-squares"` here
does, recovers the derivative. The paper finds that weighting does not help
cell-centered triangles, but its stencil there is the three cells that share a
face, none of them close across the layer. The stencil here is every cell that
shares a node, which on a layer of tetrahedra includes cells directly across
it, a small fraction of the cell height away; that is why cell-centered
`"least-squares"` holds on tetrahedra below.

The figures compare the methods along one profile: a structured block of
nodes is written as an ORDERED zone, as bricks and as tetrahedra (six to a
brick), and each method's gradient of the same values is dotted with the wall
normal `n` at a station. The samples are not on one line: nodal methods are at
the nodes of the grid line from the station's wall node, which leans away from
the normal where the grid does, and cell-centered methods at the centroids of
the cells of the column beside it. Each sample is plotted at the wall-normal
coordinate η of its layer (the nodes' distance from the wall along `n`, a
cell's the mean of its two layers), on a scale linear below the first layer
and logarithmic above it, so that every sample, the wall and the first layer of
cells included, is drawn. Each figure shows (a) the body, the grid at the
station and the grid line sampled in red, with a window close to the wall,
(b) the profile of the values, and (c) the estimated wall-normal gradients.
{doc}`../examples/gradient-profiles` makes them.

The first case has an exact gradient: a wall of radius 0.05 with grid lines
that lean away from its normal, first cells `1e-5` thick and 250 times as
wide, and `φ = tanh(D/δ)(1 + 0.3 cos 4θ)` of the distance `D` from the wall.
The exact derivative is drawn at the nodes of the grid line and, as dots, at
the centroids of the cells, so each estimate is compared with the exact value
where it is taken. The cell values are the field at the centroids, so the
comparison is of the gradients alone.

```{figure} ../_static/gradients/gradients-synthetic-febrick.png
:alt: Bricks: every method follows the exact wall-normal derivative.

On bricks, every method follows the exact derivative, the structured
differences of the ORDERED zone included.
```

```{figure} ../_static/gradients/gradients-synthetic-fetetrahedron.png
:alt: Tetrahedra: nodal methods and cell least squares follow the exact derivative, both Green-Gauss forms scatter widely next to the wall.

The same nodes as tetrahedra. The nodal methods and cell least squares stay
on the exact derivative. Both Green-Gauss forms scatter with the orientation
of each tetrahedron, most in the first layer of cells.
```

The largest relative error of each method against the exact derivative at
its own point, at the wall node and in the first two layers of cells of the
column (six tetrahedra a layer), with cell values the field at the centroids
or, as a solution file often gives them, the mean of the corners
(`--table` of the example prints it):

| Cells | Method | Values | Wall node | First layer | Second layer |
| --- | --- | --- | --- | --- | --- |
| ORDERED | differences | nodes | 0.0% | — | — |
| FEBRICK | element | nodes | 0.3% | — | — |
| FEBRICK | least-squares | nodes | 0.6% | — | — |
| FEBRICK | cell least-squares | centroid | — | 0.6% | 0.5% |
| FEBRICK | cell green-gauss | centroid | — | 0.3% | 0.0% |
| FEBRICK | cell green-gauss-corrected | centroid | — | 0.4% | 0.1% |
| FEBRICK | cell least-squares | corner mean | — | 0.7% | 0.6% |
| FEBRICK | cell green-gauss | corner mean | — | 0.4% | 0.1% |
| FEBRICK | cell green-gauss-corrected | corner mean | — | 0.5% | 0.1% |
| FETETRAHEDRON | element | nodes | 0.4% | — | — |
| FETETRAHEDRON | least-squares | nodes | 0.8% | — | — |
| FETETRAHEDRON | cell least-squares | centroid | — | 1.8% | 1.2% |
| FETETRAHEDRON | cell green-gauss | centroid | — | 207.7% | 73.7% |
| FETETRAHEDRON | cell green-gauss-corrected | centroid | — | 170.7% | 33.8% |
| FETETRAHEDRON | cell least-squares | corner mean | — | 1.9% | 1.2% |
| FETETRAHEDRON | cell green-gauss | corner mean | — | 151.5% | 25.4% |
| FETETRAHEDRON | cell green-gauss-corrected | corner mean | — | 159.3% | 84.6% |

On tetrahedra both Green-Gauss forms miss the derivative in the first layer
by more than its own size, and which of them is worse depends on the layer
and on how the cell values were found: converting nodal values to cells adds
an error of its own, and the corrected form's correction, taken from the
least-squares gradients across the thin cells, can add to or take from the
plain form's. The figures do not rank the two; they show that neither is
reliable on layers of tetrahedra.

The second case is a solution of a CFD solver, the total velocity at one
station of an ogive at Mach 7, on a mesh of bricks orthogonal to the wall with
first cells `1e-6` thick. Its file is unstructured, but the bricks follow grid
lines, so the block around the station is also an ORDERED zone and its
structured differences are the reference. Cell values are the means of the
corners, the only ones the nodal solution gives.

```{figure} ../_static/gradients/gradients-ogive-febrick.png
:alt: Ogive, bricks: the methods agree with the structured differences above the wall; at the wall node the nodal estimates are about 15% lower.

On the solver's own bricks, the methods agree closely with the structured
differences through the boundary layer, up to the shock, from the first node
off the wall. At the wall node itself the nodal estimates are about 15% lower:
the structured differences there are one-sided and second order, through the
first two layers of nodes, while a nodal estimate at a wall node has only the
first layer of cells, and the profile curves across it. Neither is the exact
derivative; the structured differences are a reference, not a solution.
```

```{figure} ../_static/gradients/gradients-ogive-fetetrahedron.png
:alt: Ogive, tetrahedra: cell Green-Gauss gradients scatter widely in the boundary layer, most in the first layer.

The same nodes and values as tetrahedra: the nodal methods and cell least
squares hold, the cell-centered Green-Gauss gradients do not, by several
times the derivative in the first layer.
```

A wall derivative, for skin friction or heat flux, is where the estimates
differ most, so compare methods there before relying on one.

So, across the thin cells of a boundary layer, prefer the nodal methods or
`"least-squares"`, and do not trust cell-centered `"green-gauss"` or
`"green-gauss-corrected"` on layers of tetrahedra. A solver's own gradient
near the wall can differ from all of them: compare methods on your mesh before
relying on one.

To check a method on your own data, difference the values along a profile
that runs through the nodes of a layer, as the grid lines of a prism or brick
layer extruded from the wall, and compare with the gradient dotted with that
line. A line through the cells instead, as from
{meth}`Dataset.slice_lines <tecio.Dataset.slice_lines>` from the centers of
wall cells, has values interpolated linearly in the cells. Its differences are
not the `"element"` gradient (on unequal spacing they weigh the two sides
differently), but both are made from the same nodal values and the same
linear interpolation, so they share errors, and agreement between them proves
little. On a curved wall such a line also carries the error of the straight
edges between the wall's nodes.

## Zones, boundaries and missing values

Each zone is differentiated on its own: a face between two zones is a boundary
face, and the gradients of the cells or nodes along it use only their own
zone. A value that is not finite (NaN or infinite, as in a blanked cell) makes
its own gradient and the gradients that use it NaN, those of its neighbors
included. Transient zones are each differentiated at their own time.

{meth}`Dataset.gradient <tecio.Dataset.gradient>` checks every zone and name
before it changes anything. It replaces an existing result only with
`overwrite=True`, and never the grid, the variable itself or a component of
another vector or tensor. Zones where the variable is passive get no result,
and a result from before is made passive there.

The result is always `float64`. The geometry of each cell is taken relative to
one of its nodes, and the distance between two cells as the difference of
those nodes plus the cells' own offsets, so grids far from the origin keep
their spacing and the numbering of the nodes does not change the result.

## Compared with Tecplot 360

Tecplot 360 differentiates finite-element zones by moving least squares by
default, or by Green-Gauss on request, and its CFD Analyzer has gradients of
its own. On meshes of thin, stretched cells these give noticeably different
gradients of the same field, as the methods here do: where the cells resolve
the field poorly the method, not the data, sets the gradient, so no one of
them is "the" gradient to match. Compare methods on a field whose gradient is
known before choosing one.

On a surface in 3-D, Tecplot returns a full 3-D gradient, fitted through the
curvature of the surface or taken from the volume zone beside it; this module
returns the part along the surface, see above.

Tecplot's *Cell Volume* and *Jacobian* of a finite-element zone, the mean of
the volumes and of their inverses over the cells around each node, are:

```python
volume = zone.cell_measures()
zone["Cell Volume"] = volume.as_nodal()
zone["Jacobian"] = (1 / volume).as_nodal()
```
