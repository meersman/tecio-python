## [Unreleased]

### Added

- **`Dataset.isosurface`:** the surfaces where a variable takes values, as
  FETRIANGLE zones facing the way it grows, contour lines on surfaces, and
  ordered zones where every grid line of one index crosses the value once,
  from the same side. Closed through saddles, cut the same however the nodes
  are numbered, staying inside concave polygons and polyhedra, warped faces
  or not, with memory bounded however long a ring, as far from the origin as
  near it, NaN-blanked cells left out, cell-centered variables
  averaged to the nodes, and the zones, groups and strands of `slice`.
- **`tolerance=` for `Dataset.slice` and `Dataset.slice_line`:** a distance in
  each coordinate within which points of different zones also join, for zones
  whose faces meet only approximately.

### Changed

- **`Dataset.slice` and `Dataset.slice_line` join zones by the rounding of
  their nodes.** With `group="all"` or `"region"`, faces of two zones join
  where their coordinates agree within a few roundings of the stored
  precision, as faces written from the same mesh do, float32 included.
  Faces that agree only more loosely, as to 1e-10, now give separate pieces
  or regions; `tolerance=` joins them. Coincident nodes of one zone that its
  cells do not share no longer join when other zones are cut with it.

### Fixed

- **Ordered slices through a saddle.** An ordered zone whose lines of one
  index each cross the plane once, but some from one side and some from the
  other, was sliced as an ordered zone, joining crossings across faces whose
  nodes are on both sides in turn; it is now cut cell by cell. A plane cuts
  a face so only where the face is warped or folded across it.
- **Slices with many regions.** `group="region"` interpolated every variable
  over the whole slice once per region, so thousands of regions took
  seconds; each variable is now interpolated once, and the points of joined
  zones are sorted once for all regions.
- **Slices far from the origin face the plane's normal.** A surface slice
  turned each cell by its area from the origin, which cancels to rounding for
  small cells far from it; the area is now taken from the cell's own corner.
- **Zones join only where they meet.** With `group="all"` or `"region"`,
  points of different zones joined within 1e-9 of the extent of all the points
  cut, so a long line, a slice reaching a far zone, or a mesh far from the
  origin could close a small gap between zones, and give the interpolated
  values of one zone to the other. A gap now stays a gap, however small next
  to the slice, and a float32 face one rounding off the next zone's, which
  0.5.4 kept apart, now joins. A point joins only the nearest point of each
  other zone, so fine float32 cells far from the origin, where a rounding is
  near a cell, keep every point. Zones storing coordinates in different
  precisions, as x in float32 in one and y in float32 in the other, join
  along each coordinate by the rounding of either.
- **Lines that branch are kept.** Where more than two segments of a slice
  of surfaces meet at a point, `Dataset.slice` and `Dataset.slice_line`
  dropped them all, and could return nothing; the lines now end there.
- **Cells of one zone that touch without sharing nodes stay apart** in
  `Dataset.slice_line`, whichever axis the line runs along. A line along an
  edge of a turned block joined them, and one along another axis did not.
