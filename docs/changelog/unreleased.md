## [Unreleased]

### Added

- **Ordered zones from finite-element ones.** `Zone.to_ordered` and
  `Dataset.to_ordered` turn FELINESEG, FEQUADRILATERAL and FEBRICK zones whose
  cells make one structured block, as solvers that write structured grids cell
  by cell do, back into ordered zones, the inverse of `to_fe`. Only the
  connectivity is read; poles, seams, O-grids, several blocks and cells
  oriented differently are refused with the reason, or kept with
  `errors="keep"`.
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
- **Gradients.** `Zone.gradient` estimates the gradient of a scalar as a
  vector and of a vector as a tensor (`T["XY"] = ∂v_x/∂y`), and `Dataset.gradient`
  stores it in every zone, like PyVista's `compute_derivative`. Methods:
  `"differences"` along the grid lines of ordered zones, `"element"` (ParaView's
  Gradient filter on simplices), `"least-squares"` over the neighbors, exact
  for linear fields at nodes and cell centroids, and `"green-gauss"` from face
  values, the gradient of a cell-centered finite-volume solver, plain or
  `"green-gauss-corrected"` for skewness and warped faces, exact for linear
  fields on volume cells of any shape and on planar surfaces. Surfaces and
  curves give the tangential gradient. Fits are solved by SVD, exact on cells
  stretched a million to one; a point whose neighbors miss a direction is NaN,
  with a warning. `Dataset.gradient` replaces a result only with
  `overwrite=True`, and never the grid or another vector's components.
  ORDERED differences are taken between neighbors, exact for coordinates
  and values far from 0; nodes on top of each other get NaN. Green-Gauss
  gives the two cells of a folded surface edge one value there.
  The user guide compares the methods along profiles through curved,
  stretched boundary layers, on bricks and tetrahedra, against the exact
  derivative at each method's own points and down to the first layer of
  cells, with a new example script that draws them and tabulates the errors.
