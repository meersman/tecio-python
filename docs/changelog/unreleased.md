## [Unreleased]

### Added

- **Integrals, fluxes, averages and loads.** `Dataset.integrate`,
  `Dataset.average`, `Dataset.flux`, `Dataset.force` and `Dataset.moment`
  integrate over lines, surfaces and volumes of every zone type, polyhedra
  included, exactly for fields linear in space. Zones at one time give a
  number (an array for forces and moments), transient zones of several
  solution times a dataset over time. `over=`
  integrates ordered zones along index lines or planes, as the mass flow
  through every plane of a duct, and `method="simpson"` uses
  `scipy.integrate.simpson` along lines and over rectilinear grids on the
  coordinate axes.
- **`Zone.cell_measures`** gives the length, area or volume of each cell.
