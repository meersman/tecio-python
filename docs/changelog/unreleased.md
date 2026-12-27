## [Unreleased]

### Added

- **`tecstack`**, a command-line tool that stacks the time steps of a transient
  file into zones with time as their last dimension, as
  `Dataset.stack_time` does: an I x J wall over T steps becomes an I x J x T
  zone, with a variable `t` of the times. `--group mesh` stacks files that
  write each step as its own strand. Volumes are left out with a warning;
  `--point`, `--line` and `--plane` extract from them at every step instead,
  repeatable and mixed, one output zone per extraction in the order given;
  `--samples N` takes each line at N points, for moving meshes. The volume is
  read a few steps at a time (`--memory`, about the GiB of values to read at
  once), so files larger than memory can be reduced. The output is written to a
  temporary file first, so an error leaves an existing output as it was. A `.plt` output warns that it stores the NaN of points
  outside the zones as 0.

- **`Dataset.slice_lines`** follows many straight lines through the zones at
  once, stepping from each cell to the one behind the face a line leaves by, so
  the cost grows with the cells crossed rather than with the zones. The points
  and values are those of `Dataset.slice_line`, in ordered, classic, FEMIXED,
  polygon and polyhedron zones; lines go on into other zones and back in
  around concave walls. Lines come in batches (`LineBatch`): flat arrays of
  points, distances and values with offsets per line, how each line ended,
  `extend()` to take the lines on from where they ended, and `to_dataset()`
  for a zone per line, with the metadata and normalized state of the dataset.
  3,507 wall-normal lines through a 3529 x 525 zone take
  3 s, where probing their points took 21.5 s.

- **Normals of curves.** `Zone.normals` gives the normals of FELINESEG
  zones, FEMIXED zones of segments and ORDERED zones of one dimension in a grid
  of two coordinates, such as the wall of a 2-D flow: the tangent turned by 90
  degrees in the grid's plane, per cell, or per node weighted by length.
- **Normals toward a volume.** `Zone.normals(toward=volume)` turns each normal
  of a surface or curve into the volume cell at it, whose nodes include all of
  the cell's, so walls point into the flow whatever the order of their nodes.
  The volume zones must have cells of one dimension more; cells stored with
  repeated nodes, such as prisms as bricks, are matched by their distinct nodes,
  and volumes joined without merging their nodes by every node at a place.
- **`Dataset.set_strand`** puts zones on one strand, for files that write each
  time step as its own strand. `ds.set_strand(1, zones=walls)` makes the walls
  one series for `stack_time`, `time_series` and `slice` with the default
  grouping, and one transient zone in Tecplot 360 in a file written from the
  dataset. Without a strand it takes one no zone is on, and it refuses a strand
  with two zones at one solution time, or one at a time that is not finite.

### Changed

- **`Dataset.nondimensionalize` is renamed `Dataset.normalize`**, and
  `Dataset.redimensionalize` is renamed `Dataset.denormalize`: the methods
  divide by any scale, of variables nondimensional already or not, and the new
  names say so. `Dataset.reference.nondimensional()` is renamed
  `Dataset.reference.normalized()`. Messages, `repr` and the documentation say
  "normalized". The old names still work and give a `DeprecationWarning`; they
  will be removed in a future release. Files keep the `NondimScale` and
  `NondimMethod` auxiliary data of 0.5, so files written before and after read
  back the same.
- **ParaView reader:** the `Redimensionalize` property is renamed `Denormalize`.
  ParaView state files that set the old property need it set again.

### Fixed

- **Strand IDs are checked.** `Zone.strand_id` and `Dataset.set_strand` take
  integers from 0 to 2,147,483,647, the range files hold: a larger one was
  written as another strand, and a float was truncated. A float is now a
  `TypeError` and an ID out of range a `ValueError`.
- **Zones selected by a repeated title are selected once.** A title shared by
  zones, listed once for each, as `[z.title for z in ds.zones]`, selected each
  zone once per listing: `stack_time` then found repeated times, and the
  selection took memory quadratic in the zones. Every method taking `zones=`
  now selects each zone once.
- **Lines and slices along a step in a wall.** A line along a face goes
  through the cells on one side of it; where that side has no cell, as past a
  step in a wall of one zone, `Dataset.slice_line` and `Dataset.slice_lines`
  now go on through the cells on the other side and back, so the whole line
  is found either way along it, with the same points and the values of one
  cell for each piece. `Dataset.slice` takes the faces of such a step, too. A
  line along an edge of a volume turned about it, which one of its planes
  only touches, is now found, at the start of a line or partway along it, in
  a zone of its own or one also holding other cells, also for a line within
  that edge, and a node off a plane by the rounding of float64 is on it. A
  face in the plane between cells whose nodes there are not merged is cut
  once.
- **Memory of probes.** `Dataset.probe` locates the points 32,768 at a time:
  the pairs of points and boxes of cells of all points at once took memory in
  proportion to the points, 16.7 GiB for a million points in a stretched
  ordered zone. A million points in a 3529 x 525 zone now take 0.4 GiB.
- **ASCII zones without a data packing are read point by point**, as Tecplot
  360 reads them. A `.dat` zone header with none of `DATAPACKING`, `F` and
  `ZONETYPE`, such as a bare `ZONE T="..."` or one with only `I=`, is of the
  legacy format, whose default is `POINT`; 0.5.3 read it as `BLOCK`, giving the
  values of the wrong variables without an error. A header with `ZONETYPE` is
  still `BLOCK` by default, and so is one with a cell-centered variable in
  `VARLOCATION`, which Tecplot writes only in `BLOCK`.
