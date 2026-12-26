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
