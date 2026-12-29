# Selecting, slicing and combining data

There are two distinct forms of selection: choosing zones and variables
without changing their topology, and choosing a portion of an ordered zone
in index space.

## Selecting zones and variables

Zone and variable selectors use zero-based indices or exact names.
Direct title-based lookup returns the first zone with a matching title;
use indices to distinguish duplicate titles. A slice of a zone collection
retains the sequence interface. To obtain another
dataset, use {meth}`~tecio.Dataset.select`.

```python
wall = ds.select(zones=["wing"], variables=["x", "y", "z", "qdot"])
```

The selected dataset references the existing arrays. For independent data
use `wall.copy(deep=True)`. A shallow copy, like selection, may retain
array aliases across datasets. The selected zone titles and variable names
are still meaningful; the order in the selection becomes the order in the
new dataset.

## Slicing ordered zones

{meth}`~tecio.Zone.isel` cuts an ordered zone by node indices, in the spirit of xarray's index-based selection. The axes are `i`, `j` and `k`,
and an index is an integer or a slice. {meth}`~tecio.Dataset.isel` cuts the same part
from every zone and keeps the sharing between them.

```python
plane = zone.isel(k=-1)  # the last K plane
```

```{figure} ../_static/dataset/index-slice.svg
:alt: Six nodes become four when selecting nodes 1 through 4, retaining three cell intervals.
:class: dark-light tecio-diagram
:width: 100%

A slice is specified in terms of node indices.
```

- An integer removes the axis, and the axes left are renumbered, so `i=0` of an IJK
  block is a zone of the old J and K. `squeeze=False`, or a slice of one node, keeps
  the axis with one node. Nothing is moved, only the dimensions change.
- Nodal variables are cut at the nodes. A cell-centered variable keeps the cells
  between the nodes: nodes 10 to 49 hold cells 10 to 48. One node keeps the cell
  above it, the last node the cell below it. A stride keeps the selected cell
  values rather than averaging skipped cells. A strided result is therefore
  an index selection, not conservative coarsening.
- The arrays are views of the data of the zone unless `deep=True`, so a slice is
  cheap, changes the original when written to, and keeps the whole array alive. A
  view with a stride is stored and written as it is. Zones of a dataset that share
  an array share the slice of it, the zone alone cannot know of the others.
- The title, solution time, strand, auxiliary data and the properties of the zone,
  such as `is_boundary` and its boundary condition, are copied. A slice at another
  boundary needs them set again. The normalized state of the data comes along.
  Ordered zones have no connectivity to cut.

## Filtering by value

{func}`tecio.var` names a variable to compare with a number or another variable.
The comparisons combine with `&` (and), `|` (or) and `~` (not) into a
{class}`~tecio.Criterion`, which holds names rather than arrays, so one
criterion applies to every zone. Put each comparison in parentheses.

```python
from tecio import var

crit = (var("Mach") > 1.2) | (var("y") >= var("x"))
mask = crit.mask(zone)  # a boolean array of the zone's nodes or cells
```

{meth}`~tecio.Zone.where` works as in xarray: the zone keeps its shape, and
values where the criterion is false become NaN, or the value given as `other`,
which a plot leaves out. {meth}`~tecio.Dataset.where` does it for every zone.

```python
fast = ds.where(var("Mach") > 1.0)
```

- Nodal variables are filled at the nodes that fail. Cell-centered ones are
  filled at the cells that fail: a cell meets a nodal criterion when all its
  nodes do, or any of them with `cells="any"`. A node meets a cell-centered
  criterion when any cell around it does.
- The grid variables of a surface or volume zone keep their values, since a plot
  needs finite coordinates. A line zone fills them too, so a line plot breaks
  there.
- Integer variables become floating point to hold NaN.
- `nan` compares as in NumPy, false except for `!=`, and a variable that is
  passive in a zone counts as `nan`.

With `drop=True` what fails is cut away, and what remains is still filled:

- An ordered zone drops each I, J or K index where nothing is kept, as xarray
  drops labels, and stays ordered. A 1-D zone keeps the points that meet the
  criterion. Cell-centered data has no values between nodes that were not
  neighbors, so dropping indices between kept ones raises for it.
- A finite-element zone keeps the cells that meet the criterion and the nodes
  they use. Polygonal and polyhedral zones cannot drop cells yet.
- {meth}`~tecio.Dataset.where` leaves out zones where nothing is kept.

{meth}`~tecio.Zone.to_fe` makes an ordered zone a FELINESEG, FEQUADRILATERAL or
FEBRICK zone, numbered as the ordered arrays are stored, for cells to be dropped
one by one.

{meth}`~tecio.Zone.to_ordered` goes the other way. Many solvers write a
structured grid as finite-element cells, a node map for cells that follow grid
lines; when the cells of a FELINESEG, FEQUADRILATERAL or FEBRICK zone make one
structured block, the zone becomes an ordered one, with I, J and K along the
first, second and third axes of the cells, so arrays can be indexed by grid
line again:

```python
block = ds.zones["fluid"].to_ordered()
wall = block["P"][0]  # the I = 0 plane, the wall if I starts there
blocks = ds.to_ordered(errors="keep")  # every zone that is one block
```

Only the connectivity is read, so the cells may be stretched, skewed or curved,
and the numbering of nodes and cells does not matter. Every cell must be
oriented alike, as `to_fe` makes them and most grid generators write them:
the same winding is not enough, each cell must also start its corners at the
same corner of the block, so that its first edge runs along the same grid
direction as every other cell's. A
zone that collapses to a pole, meets itself at a seam, wraps around as an
O-grid, holds several blocks or has cells oriented differently is refused with
the reason; {meth}`Dataset.to_ordered <tecio.Dataset.to_ordered>` raises for
all such zones at once, or keeps them as they are with `errors="keep"`.
`zone.to_fe().to_ordered()` gives back the ordered zone, except that index
dimensions of one node are dropped: an I by 1 by K zone comes back as I by K. Face-neighbor
connections, which an ordered zone does not hold, are left out with a warning.

## Combining

```python
ds.merge("other.szplt")
```

Variables are combined by name. A variable that is new to the dataset can be
combined with one of another name instead, and `join` sets what happens to the
variables only one side has:

```python
ds.merge("b.plt", variable_map={"pres": "P"})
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

Automatic grid matching is exact by default. For grids that went through
a text file, pass `rtol` to {meth}`~tecio.Dataset.merge_grids` (`grid_rtol` to
{meth}`~tecio.Dataset.merge`): the tolerance is `rtol` times the largest extent of
the grid in any direction, so it does not depend on where the origin is. A merge
that fails, grid matching included, leaves the dataset as it was: the zones, the
variables, and the arrays and connectivity that matching had already replaced.

A zone that belongs to a dataset is not moved when it is added to another one.
The other dataset gets a zone of its own that references the same arrays, so no
data is copied and values changed in place show in both. Pass `copy=True` to
{meth}`~tecio.Dataset.merge` or {meth}`~tecio.Dataset.add_zone` for independent
arrays.

## Time series

Zones of the same cells at several solution times are a time series.
{meth}`~tecio.Dataset.time_series` returns the values of one variable over the
series, time last, for spectra and averages. Time is the last axis here as in
{meth}`~tecio.Dataset.stack_time`, and NumPy's and SciPy's FFT and spectral
functions work along the last axis by default:

```python
t, p = ds.time_series("pres")  # (T,) and (534, 130, T)
spectrum = np.fft.rfft(p - p.mean(axis=-1, keepdims=True))
```

The solution times need not be evenly spaced, and neither method resamples
them. A discrete Fourier transform, as above, assumes evenly spaced samples:
check `np.diff(t)` first, or interpolate in time, or use a method for uneven
samples such as `scipy.signal.lombscargle`.

{meth}`~tecio.Dataset.stack_time` makes a series one zone with time as a
dimension, to plot, slice and write like any other zone:

```python
xt = ds.stack_time()  # 534 x 1 x 130 walls -> 534 x 130 x T
xt.set_grid(x="x", y="t")
xt.plot.contour("pres")
xt.write("wall_time.szplt")
```

| Zones of the series | Stacked zone |
| --- | --- |
| Ordered lines and surfaces | Time as the last index: I becomes I x T, I x J becomes I x J x T, I x 1 x K becomes I x K x T |
| FELINESEG | FEQUADRILATERAL |
| FETRIANGLE, FEQUADRILATERAL, FEMIXED triangles and quadrilaterals | FEBRICK, a triangle making a prism with repeated nodes |
| Ordered volumes, FE volumes | None: cut them first |

- Each strand is a series and makes one zone. Zones of other strands are
  combined only when `group=` says so, since zones of the same size need not
  be the same region. For files that write each sample as its own strand,
  `group="mesh"` makes a series of the zones of each type and size, so a file
  of walls and planes stacks to one wall zone and one plane zone, and
  `group="all"` makes all the zones given one series. To fix such a file
  once, `ds.set_strand(1, zones=walls)`, with `walls` the walls' indices,
  puts the walls on one strand: the
  default grouping then takes them as one series, and a file written from the
  dataset shows them as one transient zone. By default the transient zones
  are stacked, `zones=` picks others.
- However they are grouped, the zones of a series must match: one zone type,
  the same dimensions or numbers of nodes and cells, the same connectivity in
  the same order (set, for finite-element zones), and each variable passive in
  all of them or none, at one value location, of one shape and in one
  normalized state. Coordinates
  may change, as on a moving or deforming mesh: what matters is that a node or
  cell index is the same node or cell at every time. Solution times must be
  finite and distinct. {meth}`~tecio.Dataset.time_series` checks the same, for
  its variable.
- Every series is checked before any is stacked, so one that does not match
  raises before anything is built.
- Time is the slowest index of an ordered zone: indices of one node are
  dropped, the others keep their order, and time follows them, so every node
  of one time comes before the next. Indices are not tied to coordinates, an
  xz-plane may well be I x J, and an I x 1 x K wall becomes I x K x T, its K
  now J. A surface whose I turns counterclockwise to J in its two
  coordinates stacks to a right-handed volume in those coordinates and time.
  `axis=` instead keeps the indices as they are and puts time on the index of
  one node it names.
- A new nodal variable, `t` or `name=`, holds the time of each node. The zone
  is static, with the auxiliary data of the first zone of the series.
- A cell between two times holds the cell-centered value of the earlier one.

A node of every zone stacked is a time history, a point probe by index:

```python
history = ds.isel(i=400, k=0).stack_time()  # one I-ordered line, I = time
history.plot.line("t", "pres")
```

## Slicing by planes and lines

{meth}`~tecio.Dataset.slice` cuts the zones by planes, at any angle and through
any cells. `x=`, `y=` and `z=` are values of the first, second and third grid
variable, whatever their names, and `plane=(A, B, C, D)` is the plane
`A x + B y + C z + D = 0`:

```python
stations = ds.slice(x=np.linspace(0.2, 0.45, 11))  # 11 parallel planes
tilted = ds.slice(plane=(1.0, 0.0, 1.0, -0.3))
line = ds.slice(y=0.5, z=0.0)  # where two planes meet
section = ds.slice(y=0.5, zones=["wing"])  # a surface cut to a line
```

The slice interpolates linearly along the edges of the cells the plane crosses,
so a linear field is exact on it, and a cut has no holes where the zone has
none. A volume cuts to a surface, a surface to a line and a line to points:

| Zone cut | Slice |
| --- | --- |
| Ordered, each line of one index crossing the plane once | Ordered, of the other indices: an IJK block cut across I is a JK zone |
| Other ordered zones, FE and FEMIXED volumes | FEQUADRILATERAL, a triangle with a repeated node |
| FEPOLYHEDRON | FEPOLYGON, a polygon per cell |
| Surfaces | An I-ordered line, or FELINESEG when the pieces do not chain into one |
| Lines | Points, one I-ordered zone |

- Without `zones=`, the zones whose cells have the dimension of the grid are
  cut: the volumes of a 3-D grid. Name zones, or set a 2-D grid, to cut
  surfaces.
- `group="zone"`, the default, gives a slice per zone cut, titled after it.
  `group="all"` joins the slices of each time, points that coincide merged,
  and `group="region"` makes one zone per connected piece of them.
- Points of two zones coincide where every coordinate differs by no more than
  the rounding of the nodes they are cut from, so a gap between zones stays,
  however small, and zones meeting at nodes they both have join. For zones
  whose faces meet only approximately, `tolerance=` gives a distance in each
  coordinate to join within. A point joins only the nearest point of each
  other zone, so a merged point is never two points of one zone, and within one
  zone cells join only at nodes they share.
- A merged point has one value: the first finite value of the zones meeting
  there, in strand order, so a zone where the variable is passive leaves it to
  the next. Where those values differ, as across a discontinuity between
  blocks, a warning names the variables; `group="zone"` keeps each zone's
  values.
- A region is known by the strands of the zones it is cut from, so its strand
  and number stay the same over time whatever order the zones are listed in.
  A `group="all"` slice takes its strand the same way: when a plane cuts other
  zones at other times, as a block moving across it, the slices are other
  strands, not one series. Where each sample is its own strand, combine them
  with `stack_time(group="mesh")`.
- Nodal values are interpolated. A cut cell keeps the value of its cell, and
  cell-centered values make the slice unstructured.
- A slice keeps the solution time of its zone. Transient zones give a strand
  per plane, numbered from 1 or `strand_id=`, so the slices of one plane stack
  with {meth}`~tecio.Dataset.stack_time`. A grid that does not move is cut
  once: the slices of every time share their grid and connectivity, in memory
  and in a file.
- On a moving mesh, a plane can cut other cells at other times. Those slices
  are a series of slices, but not the same points over time, so
  {meth}`~tecio.Dataset.stack_time` and {meth}`~tecio.Dataset.time_series`
  refuse them: probe fixed points instead. Ordered slices are the points where
  each grid line meets the plane, and stack whichever cell of the line that is.
- Each slice has an auxiliary item `Slice` describing the cut, and `SliceCells`,
  a digest of the edges and cells it comes from that the time-series checks
  compare.
- `i=`, `j=` and `k=` cut ordered zones at a node index, as `isel` does.

{meth}`~tecio.Dataset.slice_line` cuts the straight line between two points.
The points of the line are where it crosses cell faces, ordered from the start
to the end and clipped to them, one zone per piece of line inside the zones:

```python
profile = ds.slice_line((0.4, 0.069, 0.0), (0.4, 0.076, 0.0))
profile.plot.line("uvel", "y")
wall = ds.slice_line((0.0, 0.5, 0.0), (2.0, 0.5, 0.0), zones=["wall"])
```

A line in 3-D is where two planes holding it meet. A zone lying in one of them,
such as a wall surface under a line along it, is kept whole for the other, so
the line is found on the surface. Name the surface zones with `zones=`, as the
volumes are cut otherwise.

### Many lines

{meth}`~tecio.Dataset.slice_lines` follows many lines at once, such as the
normals of a wall for boundary-layer profiles, a rake in a wake, or lines of
sight to integrate along. Each line steps from its cell to the one behind the
face it leaves by, so the cost grows with the cells it crosses, not with the
size of the zones, and the lines of a batch step together. Thousands of lines
through a zone of millions of nodes take seconds.

The lines come in batches, {class}`~tecio.LineBatch`, so each can be reduced
and dropped. A batch holds the points of all its lines in flat arrays, line
`l` at `offsets[l]:offsets[l + 1]`:

```python
starts = wall_points  # (n, 3)
ends = wall_points + 0.01 * wall_normals
for batch in ds.slice_lines(starts, ends, variables=["uvel", "temp"]):
    for l in range(len(batch)):
        points = batch.line(l)
        u = batch.values["uvel"][points]
        height = batch.distance[points]
        ...  # a thickness, a maximum, an integral
profiles = next(ds.slice_lines(starts[:10], ends[:10])).to_dataset()
```

- The points and nodal values are those of
  {meth}`~tecio.Dataset.slice_line`: one point where the line crosses a face,
  with values linear along the edges of that face, and the start and end. A
  cell-centered value is that of the cell, per piece between two points,
  `batch.piece(l)`. Where a line goes through a node, `slice_line` gives the
  point twice; a line here gives it once, so the distance always increases.
- A line goes on into other zones, and out of the zones and back in, around a
  concave wall: the piece outside has no cell, and NaN cell-centered values.
  `batch.status` tells how each line ended: `"end"`, `"left"` the zones first,
  or `"outside"`, no cell at its start.
- A start on the face between two zones goes on in the zone ahead of it.
- A start on a curved wall can be just outside its cell, by rounding or by the
  curve of the face. The line then starts on the wall: its first distance is
  not 0, but a little more.
- A line along a face or edge goes through the cells on one side of it, and
  along the boundary of the zones through the cells there, as `slice_line`:
  from its start, into the next zone, such as a block whose side it runs
  along, and past a step in a wall, going back to its side where there are
  cells again. A cell-centered value is that of one cell, never a mean of the
  two sides. A line along an edge of a box turned about it, which a plane
  only touches, is cut by other planes through it. A line that starts outside
  the zones is `"outside"`, even if it runs into them.
- `cells=` gives the cell of each start when it is known, such as the cell at a
  wall face, and saves the search. `batch.extend(new_ends)` takes lines on from
  where they ended, from the cell they ended in.
- `batch=` bounds the memory: about 200 bytes a point found, the values aside.
  The cells and neighbors of a grid are made once a call, for all its batches
  and their `extend`, and go with them: coordinates may change in between.
- `to_dataset()` keeps the units, reference state, vectors and grid axes of the
  dataset, and the normalized state of the values; the distance is a new
  variable, `distance=` names it. A variable passive in every zone a line
  crosses is passive in its zone, as for `slice_line`. At the point between a
  zone where a variable is passive and one with it, it has the value of the
  second, either way along the line. A variable normalized in some zones and
  not in others is an error, as for `slice_line`.

## Isosurfaces

{meth}`~tecio.Dataset.isosurface` cuts the zones where a variable takes a
value, as {meth}`~tecio.Dataset.slice` cuts them by a plane: by linear
interpolation along the edges of the cells, so the variable is the value on
it, and each other variable is interpolated:

```python
sonic = ds.isosurface("mach", 1.0, group="all")  # one surface of all the blocks
shells = ds.isosurface("temp", [300.0, 400.0, 500.0])  # a zone per value
isobars = ds.isosurface("pres", 1.0e5, zones=["wing"])  # lines on a surface
sonic.write("sonic.szplt")  # only the surface: a small file
small = ds.select(variables=["x", "y", "z", "mach", "pres"]).isosurface("mach", 1.0)
```

The surface carries every variable of the dataset; select the variables first
to keep only some.

| Zone cut | Isosurface |
| --- | --- |
| Ordered, each line of one index crossing the value once, all from the same side | Ordered, of the other indices |
| Other ordered zones, FE, FEMIXED and FEPOLYHEDRON volumes | FETRIANGLE |
| Surfaces | Contour lines: an I-ordered line, or FELINESEG when the pieces do not chain into one |
| Lines | Points, one I-ordered zone |

- Each triangle runs counterclockwise about the way the variable grows, so its
  normal points to higher values: outward on a sphere of a growing radius. The
  way is that of the edges the triangle's points are cut on, kept for a point
  at a node too; a triangle whose points are all at nodes faces away from the
  cell it is cut from. This orients the surface; a physical normal, as for a
  flux, is the variable's gradient, interpolated to the surface as any other
  variable. An ordered surface keeps the order of its grid, and faces the way
  its indices do.
- A cell is cut in a ring of points, one on each edge crossing the value. A
  ring of three or four points is one or two triangles, a quadrilateral split
  across its shorter diagonal, or across the other where that one lies outside
  it. A ring of five or more, which an isosurface need not hold flat, is fanned
  about a point added at its middle, whose values are the mean of the ring's.
  A concave ring that does not wind once about its middle is cut into
  triangles of its own points instead. In a concave polyhedron, where the
  middle or a diagonal can be outside the cell, a ring is cut into triangles
  of its points that stay inside the cell, every point of them, not just a
  few: its projection's ears if they do, else the least area in all, a long
  ring's ears clipped one at a time first. A ring with none, or too long to
  search, is left out with a warning rather than leave the cell. Whether a
  triangle is inside is found with each coordinate scaled to the cell's
  extent in it, where the cell's faces are also cut into triangles: a thin
  cell, as in a boundary layer, is cut as a round one. A face whose nodes are
  off its plane, as a warped face is, does not make its cell concave, and a
  triangle may be off that face, and that face alone, by as far as its nodes
  are off each of its triangles. That and the rounding of each coordinate are
  each taken along the direction a distance is measured in, so a cell unsure
  in one coordinate, for a warped face or for being far from the origin in
  it, is as sure as ever in the others. A triangle is too flat to keep only
  when it is flat to a rounding of its points. Points next to each other in a
  ring, on edges with a node in common, both a rounding from that node in
  each coordinate (and, on an edge only a few roundings long, nearly at it
  by their weights), as where the value is a rounding off the node's, are
  one point, so such a value cuts the cell as the node's value does; points
  close to each other but not at a node, as halfway along edges a few
  roundings long, stay apart.
- A face whose nodes are above and below the value in turn, a saddle, is cut
  the same from both its cells, so the surface has no holes where the zone has
  none. Each run of nodes below the value is cut off, the nodes above joined
  across the face, on bricks and on convex faces of polyhedra and polygons
  alike, however the nodes are numbered. A concave face or polygon is cut into
  triangles of its nodes first, the same for both its cells, so the surface or
  contour line bends round inside it; it is found concave, and cut, with each
  coordinate scaled to the extent of the face's cells in it, so the same
  however far off other cells are; a polygon by its own extent, but no
  coordinate's taken as less than the lesser of the other two, so a polygon a
  little off its plane is cut as the plane one. An ordered zone whose lines
  cross the value from either side is cut cell by cell for this, unstructured.
- Polygons and polyhedron faces are assumed planar or nearly so. A strongly
  nonplanar polygon does not define one surface between its nodes, so its
  contour or surface may follow any of several; where that geometry matters,
  split such polygons into triangles before extracting.
- A node at the value counts as above it: the surface is that just below the
  value, its points at such nodes merged. A layer of nodes at the value is cut
  from the cells below it: once where the cells on its other side are above,
  and twice, two sheets facing apart, where they are below too, as along a
  ridge at the value; zones joined with `group="all"` or `"region"` keep both
  sheets, even where the layer is the face between two zones. Where nodes at
  the value meet, the surface can touch itself, more than two triangles sharing
  an edge.
- Cells with a node where the variable is not finite, as blanked by NaN, are
  not cut. Zones where the variable is passive are not cut.
- A cell-centered variable is averaged to the nodes first, as
  {meth}`~tecio.Located.as_nodal` does. A cut cell keeps the values of its
  cell, and cell-centered values make the surface unstructured.
- `zones=`, `group=`, `strand_id=` and `tolerance=` are as for `slice`, and
  each surface has an auxiliary item `Isosurface` describing it. The surface
  depends on the values, so each time is cut on its own and the surfaces of
  transient zones do not share their grid.

## Probing points

{meth}`~tecio.Dataset.probe` returns the values at points, one I-ordered zone of
the points:

```python
probe = ds.probe([(0.4, 0.0712, 0.0), (0.3, 0.059, 0.0005)])
probe = ds.probe(x=np.linspace(0.2, 0.4, 50), y=0.07, z=0.0)
history = ds.probe((0.4, 0.0712)).stack_time()  # a time history
```

- A k-d tree of the nodes finds the cells near each point, and the cell that
  holds it gives the values, interpolated linearly. An ordered zone is searched
  through the boxes of blocks of its cells instead, which needs no tree of a
  large grid.
- A point in no zone has NaN. A point in more than one zone takes the values of
  the first, in the order of `zones=` or of the dataset, and a warning tells
  when the zones differ there. A strand keeps the place where it first comes,
  so the same zone wins at every time. A zone holding the point as its
  coordinates are stored comes before one holding it only within their
  rounding.
- Long thin cells, as in a boundary layer, hold points as well as any: only
  simplices of repeated nodes are left out. A point on a node or face takes
  nothing from the nodes off it, so a NaN there does not spread.
- Polygons and polyhedra are split around the mean of their face nodes,
  but whether a point is in one is told by its faces: on one of them, or wound
  around by them. A point in the opening of a concave cell, where that mean may
  lie, is outside it, and a point on its faces or corners inside. A point on a
  face takes the values of the face's nodes only, a node's own value on a
  node, whatever field they hold, nodes in line with others included. A point
  is on a face within a little of the cell's depth, or the rounding of the
  stored coordinates along the axes crossing the face, so polyhedra 1e-9 thin
  hold their points as any other, in single precision too, and far from the
  origin. That rounding only finds points no cell holds as stored: a node or
  the inside of a cell as stored comes first, so a cell one single-precision
  step wide keeps its values at its nodes and center.
- As for slices, the zones whose cells have the dimension of the grid hold the
  points. Set a 2-D grid to probe surfaces.
- Transient zones give a probe per time, static zones holding points at every
  time, which stacks to a time history.
- Cell-centered values are those of the cell, and every probed value is nodal.

A probe of one point scales the dataset by the state there, such as the free
stream:

```python
ds.normalize(by=ds.probe(x=-10.0, y=0.0, z=0.0))
```

Every variable with a value other than zero at the point is divided by it, the
grid left out and the reference velocity components by the speed. The method
is recorded as `point`, so {meth}`~tecio.Dataset.denormalize` undoes it.
A mapping `{name: value}` scales by values given directly.

## Scope of selection

The slices and probes interpolate linearly within the cells, and are exact for
fields that vary linearly. They do not extract isosurfaces, interpolate onto
another grid, or take blanking into account.
