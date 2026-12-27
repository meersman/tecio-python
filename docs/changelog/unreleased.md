## [Unreleased]

### Added

- **`tolerance=` for `Dataset.slice` and `Dataset.slice_line`:** a distance in
  each coordinate within which points of different zones also join, for zones
  whose faces meet only approximately.

### Fixed

- **Zones join only where they meet.** With `group="all"` or `"region"`,
  points of different zones joined within 1e-9 of the extent of all the points
  cut, so a long line, a slice reaching a far zone, or a mesh far from the
  origin could close a small gap between zones, and give the interpolated
  values of one zone to the other. Points now join where each coordinate
  differs by no more than the rounding of the nodes they are cut from, so a
  gap stays a gap and zones meeting at nodes they both have still join.
- **Cells of one zone that touch without sharing nodes stay apart** in
  `Dataset.slice_line`, whichever axis the line runs along. A line along an
  edge of a turned block joined them, and one along another axis did not.
