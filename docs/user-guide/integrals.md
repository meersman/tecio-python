# Integrals, fluxes and loads

A {class}`~tecio.Dataset` integrates its variables over the cells of zones:
lines along their length, surfaces over their area, volumes over their volume.
Every method takes the zones to integrate over, `zones=`, with no default, since
a dataset usually holds volumes and the surfaces bounding them together.

| Method | Gives |
| --- | --- |
| {meth}`~tecio.Dataset.integrate` | `∫ f dV`, or the length, area or volume with no variable |
| {meth}`~tecio.Dataset.average` | `∫ f w dV / ∫ w dV`, by area or volume, a variable, or a flux |
| {meth}`~tecio.Dataset.flux` | `∫ w v·n dA` through surfaces, or curves of a 2-D grid |
| {meth}`~tecio.Dataset.force` | `-∫ (p - p_ref) n dA + ∫ τ dA` on surfaces |
| {meth}`~tecio.Dataset.moment` | `∫ (r - r₀) × dF` about a point |
| {meth}`Zone.cell_measures <tecio.Zone.cell_measures>` | the length, area or volume of each cell |

```python
volume = ds.integrate(zones="fluid")
mass = ds.integrate("rho", zones="fluid")
ds.set_vector("velocity", ["u", "v", "w"])
mdot = ds.flux("velocity", zones="outlet", weight="rho")
t_mass = ds.average("T", zones="outlet", weight="rho", flux="velocity")
lift_drag = ds.force("p", zones="wing", reference=p_inf, toward="fluid")
```

## What they return

A result over static zones is a number, or for forces and moments an array of
the X, Y and Z components, ready to use in arithmetic or to store, as a new
variable or in the auxiliary data. When some of the zones are transient, and
they span more than one solution time, the zones of each time are summed, with
the static zones at every time, into a dataset of one I-ordered zone of the time
`t` and the results, which plots, writes and feeds back into other methods like
any dataset. Each strand must then have zones at the same times, so that every
time sums the same surfaces:

```python
history = ds.force("p", zones=walls, toward="fluid")  # t, F_x, F_y, F_z
history.zones[0]["F_x"].mean()
```

## How values are integrated

Nodal values are integrated exactly for a field linear in space, in every cell
type. Each cell is split into triangles or tetrahedra about the mean of its
corners, a face about the mean of its corners, and the values at those means are
the same means of the values. On a 1-D line this is
{func}`scipy.integrate.trapezoid` over the arc length. Faces are split alike in
the two cells they bound, so the cells of a mesh fill its volume without gaps,
warped faces and polyhedra included, and collapsed corners, as a tetrahedron
stored as a brick, count once. Cell-centered values are multiplied by the
cell's measure. When the values of one integral are at both locations, the
nodal ones are integrated over each cell and the result multiplied by the
cell-centered ones, so a uniform cell-centered pressure on a closed surface,
warped or not, gives no force or moment, and adding a cell-centered term to an
integral leaves the others as they were.

Volumes are positive however the cells are numbered, left-handed included.
Each cell is measured from one of its own nodes before any mean is taken, so
thin cells far from the origin keep their precision. A single node of an
ordered zone is a cell of no measure, with integrals of 0. Cells whose values are not
finite, as cells blanked with NaN, are left out, of the numerator and the
denominator of an average alike.

NumPy and SciPy have no quadrature over cells of arbitrary shape, so this one
is NumPy throughout. `method="simpson"` uses {func}`scipy.integrate.simpson`
instead for nodal values of ordered zones: along each line over its arc length,
fourth order on straight lines such as wall-normal profiles, and over planes and
volumes only of rectilinear grids on the coordinate axes: each index direction
runs along one coordinate of its own, strictly increasing or decreasing, with
the other coordinates exactly constant along it. The spacing may vary, and the
index axes may map to the coordinates in any order. The check is exact, so no
tolerance decides whether a nearly flat or nearly parallel grid passes; any
other grid, curved, rotated or tapered, is refused, with `method="trapezoid"`
to use instead. So is a line with two consecutive nodes at one place.

## Directions of fluxes and forces

Fluxes and forces need cells of one dimension less than the grid: surfaces in a
3-D grid, or curves in a 2-D grid, whose results are then per unit depth. The
normals follow the order of each cell's nodes, as in {meth}`Zone.normals
<tecio.Zone.normals>`, which may differ from zone to zone. `toward=` turns them
into the volume zones given, by index, title or zone, so a flux through a wall
is positive into the flow and a force is the one the flow exerts on the wall:

```python
drag = ds.force("p", zones=["wing", "fuselage"], toward="fluid", shear="tau")[0]
pitch = ds.moment("p", zones="wing", origin=(0.25, 0.0, 0.0), toward="fluid")[1]
```

Polygon zones keep the direction of their faces, `toward=` does not take them.
For transient zones, each surface turns into the static volumes and those at
its own solution time. A static surface turns into the static volumes and
those at each solution time of the results, so a fixed wall beside a moving
body is oriented anew at every time; with volumes at several times and no
transient surface to give the times, the call is refused.
A mass-flux-weighted average weighs the parts of a surface the flow goes back
through negatively, so it may lie outside the values there.

## Along lines and planes

`over=` integrates ordered zones along some index directions only, at every
node of the others: `"j"` the J-lines at each I, `"jk"` the JK-planes at each I.
The result is a dataset of a zone per zone, of the other directions, with the
grid variables at the centroid of each line or plane. A cell-centered variable
is integrated over the mid-surface of each cell layer and given at the cells.

```python
wake = ds.integrate("u_deficit", zones="wake", over="j")
along = ds.flux("velocity", zones="duct", weight="rho", over="jk")
```

A flux over lines or planes is positive toward increasing index of the other
direction, the I of `over="jk"`, whichever way the J and K of the zone run.
For cell-centered values, each layer of cells faces from its own lower plane to
its upper one, however skewed its neighbors. A
result named as a grid variable is named with the method appended, `x_integral`,
since the grid variables hold the centroids.
