# Changelog

Notable changes to this project are documented below.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- Loading a GRID file with SOLUTION files takes solution time, strand, zone
  properties and zone auxiliary data from each SOLUTION file, and gives a dataset of
  file type FULL.
- A SOLUTION file needs no nodal variable, so cell-centered values can be written
  with `write(solution, grid=grid)`. `write_ordered_zone(dimensions=...)` gives the
  dimensions of a zone that has only cell-centered data.
- `write(solution, grid=grid)` checks both files first, writes temporary files and
  replaces the existing files only when both are complete.
- `validate(writable=True, grid=path)` checks the GRID and SOLUTION pair.
  `validate()` reports a variable in two nondimensional states.
- `merge` is done or not at all, grid matching included, and `merge_grids` puts the
  arrays and connectivity back if it fails.
- The dataset keeps track of the zones that hold each array, so `zone[name]` no
  longer searches every zone.
- `Located` arrays from `zone[name]`, with `as_nodal()` and `as_cell_centered()`,
  and `PassiveVariable` for a variable with no data in a zone.
  In-place writes into shared data are guarded for every NumPy spelling, location
  mixing raises in NumPy functions too, and reordered or reshaped results are plain.
- `set_passive()` on `Dataset`, `Zone` and `Variable`. `None` is no longer accepted
  as a value.
- `Dataset.add_variable(name, values, func, ...)` and `ignore_divide_by_zero()`.
- `SharingWarning`, read-only sharing zones, `Variable.sharing` and
  `Zone.connectivity_sharing`.
- `Dataset.reference` with variables, constants and properties, zone boundary
  properties, and rules for density, incompressible flow and the reference
  variables written.
- `Dataset.units` and `Dataset.labels`.
- `Dataset.nondimensionalize()` and `redimensionalize()`.
- `Dataset.select()`, `write(grid=...)` for GRID and SOLUTION files, and
  `load_tecplot()`.
- `Zone.shape`, `cell_shape`, `cell_dimensions` and `active_axes`, and
  `Zone.is_initialized` and `initialize()` for zones whose dimensions are not known
  yet.
- Writing raises if an integer is outside the range of its stored type, and if a
  zone has fewer active nodal variables than it needs, except in a SOLUTION file.
- `Dataset.validate()`, `Zone.validate()` and `Variable.validate()`, which raise one
  `ValueError` listing every problem or, with `raise_errors=False`, return them.
  `format=` also checks what a file format cannot store exactly. `write()` validates
  before it creates a file.
- `Dataset.create_ordered_zone()`, `create_fe_zone()`, `create_femixed_zone()` and
  `create_poly_zone()`, keyword-only, with identical names for the shared arguments.
- Finite-element zones can be made from `num_nodes` and `num_elements` (and
  `num_faces` for poly zones) and given their connectivity later with
  `zone.node_map = ...`, `Zone.set_sections()` or `Zone.set_faces()`. Until then
  `node_map` and the other connectivity properties are `None`, and `validate()`
  reports the missing connectivity.
- The `Zone` and `Dataset` reprs show whether a zone is initialized.
- `Zone.isel()` and `Dataset.isel()` slice ordered zones by node index with integers
  and slices on `i`, `j` and `k`. Cell-centered variables keep the cells between the
  selected nodes, integers remove the axis, and the arrays are views unless
  `deep=True`. `Dataset.isel()` keeps the sharing between zones.
- `Dataset.validate(writable=True)` makes the check `write()` makes, for the same
  zones, variables and grid variables, with `grid`, `face_connections` and
  `skip_empty_zones`. `DatasetReference.nondimensional()` lists the nondimensional
  variables.
- `Dataset.write(strict=True)` raises the first warning instead of emitting it.
  `validate(format=...)` also reports the zone types the format cannot hold.
- Loading a GRID file and then a SOLUTION file joins their zones one for one, and
  zones with an equal grid share it. A SOLUTION file with another number of zones
  raises.

### Changed

- The nondimensional scale is kept with the arrays, not the dataset. Replaced data is
  dimensional, copies that share an array agree after `inplace=True`, and a variable
  in two states across zones cannot be scaled or written.
- `write(grid=path)` writes a shared grid once for each zone, with a
  `SharingWarning`, so the GRID file has as many zones as the SOLUTION file. It
  raises for a zone with solution data and no grid data.
- Grids are matched exactly by default. `merge_grids(rtol=...)` and
  `merge(grid_rtol=...)` set a tolerance, relative to the largest extent of the grid
  rather than its largest coordinate, so a grid far from the origin is not merged
  with a shifted one.
- A failed `merge()` leaves the dataset as it was.
- `nondimensionalize(by="min")` and `by="max"` skip zones without values.
- `Dataset.create_zone()` is replaced by the four `create_*_zone()` methods.
- `Dataset.variables`, `TecplotReader.variables` and `TecplotWriter.variables` are now
  `variable_names`, freeing `variables` for a future view of a variable across all
  zones.
- `Dataset.branch_sharing(variables, zones)` takes variables first.
- Writing a zone with no data of its own raises unless `skip_empty_zones=True`.
- Ordered zone arrays have the shape of the axes with more than one node, so a
  `(4, 3, 1)` zone holds `(4, 3)` and `(3, 2)` arrays. `(4, 3, 1)` input is still
  accepted. Zones that share an array must have identical dimensions, and nothing
  can be shared from an uninitialized zone.
- `zone[name, location] = values` is removed, use
  `zone.add_variable(name, values, location=...)`. `value_location` of
  `add_variable` is now `location`, and `value_locations` of `Zone` and
  the `create_*_zone` methods is now `locations`.
- A zone built from arrays of different shapes infers cell-centered locations when
  one reading fits them all.
- An array taken from a `Variable`, a stored `zone[name]` array or `get_array` brings
  the dimensions and value location of its zone, which an initialized zone must match.
- A variable keeps its value location when new data is assigned, and values that
  fit more than one location raise.
- DAT files write integers exactly.
- `reference_variables` and `reference_constants` are replaced by
  `Dataset.reference`.

---

```{include} changelog/v0.4.3.md
:heading-offset: 1
```

---

```{include} changelog/v0.4.2.md
:heading-offset: 1
```

---

```{include} changelog/v0.4.1.md
:heading-offset: 1
```

---

```{include} changelog/v0.4.0.md
:heading-offset: 1
```

---

```{include} changelog/v0.3.3.md
:heading-offset: 1
```

---

```{include} changelog/v0.3.2.md
:heading-offset: 1
```

---

```{include} changelog/v0.3.1.md
:heading-offset: 1
```

---

```{include} changelog/v0.3.0.md
:heading-offset: 1
```

---

```{include} changelog/v0.2.4.md
:heading-offset: 1
```

---

```{include} changelog/v0.2.3.md
:heading-offset: 1
```

---

```{include} changelog/v0.2.2.md
:heading-offset: 1
```

---

```{include} changelog/v0.2.1.md
:heading-offset: 1
```

---

```{include} changelog/v0.2.0.md
:heading-offset: 1
```

---

```{include} changelog/v0.1.1.md
:heading-offset: 1
```

---

```{include} changelog/v0.1.0.md
:heading-offset: 1
```

---

[Unreleased]: https://github.com/meersman/tecio-python/compare/v0.4.3...HEAD

```{toctree}
:hidden:
:maxdepth: 1
:caption: Changelog
:glob:

changelog/*
```
