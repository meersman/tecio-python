## [Unreleased]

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

- **ASCII zones without a data packing are read point by point**, as Tecplot
  360 reads them. A `.dat` zone header with none of `DATAPACKING`, `F` and
  `ZONETYPE`, such as a bare `ZONE T="..."` or one with only `I=`, is of the
  legacy format, whose default is `POINT`; 0.5.3 read it as `BLOCK`, giving the
  values of the wrong variables without an error. A header with `ZONETYPE` is
  still `BLOCK` by default, and so is one with a cell-centered variable in
  `VARLOCATION`, which Tecplot writes only in `BLOCK`.
