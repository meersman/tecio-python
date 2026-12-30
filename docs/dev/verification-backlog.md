# Numerical verification backlog

Defects and planned checks for the package itself, kept beside the tests that specify
them. A defect counts as found once its test is well defined, has a valid nearby
control, and the expected value comes from something other than tecio (a closed
form, an independent formula in `tests/numerical_reference.py`, or a documented
invariant). The test is committed as `pytest.mark.xfail(strict=True, reason="NV-xx:
…")`; fixing the package makes it pass unexpectedly, which fails the run until the
marker is removed and the entry is closed here.

IDs are stable: NV-01 to NV-42 come from the original verification plan, new ones
continue from NV-43. Each entry gives the smallest input, the expected and observed
results, the revision it was seen on, the test node ID and the control.

## Status

| ID | Area | Status |
|---|---|---|
| NV-01 | Isosurface of thin tetrahedra near large coordinates | Open |
| NV-02 – NV-04 | Concave and warped polygon cuts | Open |
| NV-05, NV-06 | Coincident sheets, ridge values, saddles | Open |
| NV-07 | Disconnected regions in groups and probes | Open |
| NV-08, NV-09 | Lines and slices across steps and gaps | Open |
| NV-10 | ParaView plugins under pvpython | Open |
| NV-11 | Integer overflow in vector arithmetic | Open |
| NV-12 | Isosurface face frames: work scaling | Open |
| NV-13 | Negative face references | Open |
| NV-14 – NV-18 | Integrals and loads: time histories, closed bodies, thin layers | Open |
| NV-19 | Integrals: work scaling with time steps | Open |
| NV-20 | Station fluxes with reversed indices | Open |
| NV-21 – NV-25 | Gradients: stretched, coincident and curved cells, independent reference | Partly covered by `tests/test_mms_gradients.py` |
| NV-26 | Gradient overwrite on a live dataset | Covered (`test_dataset_gradients.py::TestDatasetNames`) |
| NV-27 | Scattered polyhedral faces: work scaling | Open |
| NV-28 – NV-30 | Green–Gauss face values, independent centroids | Partly covered by `tests/test_mms_gradients.py` |
| NV-31 | Wall-normal derivative across a layer | Partly covered (`test_mms_gradients.py::test_wall_layer`) |
| NV-32 – NV-35 | Curved boundary layer, wall stencils | Wall stencils covered (`test_dataset_gradients.py::TestWallStencil`) |
| NV-36, NV-37 | `to_ordered` with shared maps | Covered (`test_dataset_where.py::TestToOrdered`) |
| NV-38, NV-39 | Append modes leak a reader and a temporary file | Closed: append modes removed |
| NV-40 | Time-series checks leave state unchanged on failure | Covered (`test_dataset_timeseries.py::TestCompatibility`) |
| NV-41 | Failure atomicity of rejected operations | Covered (`helpers.snapshot_dataset`) |
| NV-42 | Memory: backing buffers across operations | Open |
| NV-43 | Plain Green–Gauss on tetrahedra does not converge | **Open defect** |
| NV-44 | Green–Gauss on flat tetrahedra worsens with aspect ratio | **Open defect** |

## Open defects

### NV-43 · Plain Green–Gauss on tetrahedra does not converge

- **Smallest input.** Unit box, 7, 13 then 25 nodes a side, each brick split into six
  tetrahedra about its 0–6 diagonal. Cell values of
  `sin(1.3x + 0.4)·cos(0.7y − 0.2)·sin(2.1z + 0.5) + 0.5` at the exact centroids.
- **Expected.** The maximum gradient error falls at least at first order, as it
  does for every other method.
- **Observed.** The error stays near 0.7 at every level (order ≈ 0), on the box and
  on a curved annulus. `least-squares` and `green-gauss-corrected` on the same cells
  converge at first order, which rules out the reference.
- **Seen on.** 0af35bc.
- **Tests.** `tests/test_mms_gradients.py::test_consistent[FETETRAHEDRON-cell-green-gauss]`;
  the sweep `test_order_of_accuracy[...-FETETRAHEDRON-cell-green-gauss]` (expected
  `AccuracyError`). The error is held within 1.25 times the recorded one, by an
  ordinary assertion, at every level computed: 7, 13 and 25 nodes on the box
  (0.7003, 0.7180, 0.7261) and the annulus (0.7784, 0.7950, 0.8140), and in the
  unmarked `test_known_deficiency_nv43_bounded`.
- **Control.** The same test for `green-gauss-corrected` and `least-squares`, and the
  discrete divergence theorem
  (`test_green_gauss_divergence_theorem[green-gauss-FETETRAHEDRON-box]`), which
  passes: the face fluxes cancel; the face values are inconsistent, not lost.
- **Note.** The documentation says only that plain Green–Gauss is not exact on
  tetrahedra. Either the face interpolation is fixed, or the documentation states
  that the method is inconsistent on tetrahedra and `auto` never picks it there.

### NV-44 · Green–Gauss on flat tetrahedra worsens with aspect ratio

- **Smallest input.** `1 − exp(−z/δ)·cos(πx)·sin(πy)`, δ = 0.01, on 9×9 nodes
  tangentially and 30 wall-normal layers growing by 1.2 from the first spacing h0,
  bricks split into six tetrahedra; cell values at the exact centroids.
- **Expected.** Relative to the wall slope, the error of ∂f/∂z is at most 5 % in
  the cells with a face on the wall and in the whole first layer (picked by
  connectivity: a layer of tetrahedra has centroids at h0/4, h0/2 and 3h0/4), and
  at most 1 % beyond it, at h0 = δ/20 and δ/40. Halving h0 reduces the first-layer
  error to at most 0.65 times and does not increase it beyond.
- **Observed.** Maximum errors over the wall slope at h0 = δ/20 → δ/40:

  | Method | Wall-face cells | First layer | Beyond, z < 3δ |
  |---|---|---|---|
  | least-squares (control) | 2.5 % → 1.3 % | 2.7 % → 1.4 % | 0.21 % → 0.19 % |
  | green-gauss | 209 % → 424 % | 341 % → 677 % | 291 % → 591 % |
  | green-gauss-corrected | 50 % → 102 % | 50 % → 102 % | 22 % → 38 % |

  Both Green–Gauss variants roughly double their error each time h0 halves.
- **Seen on.** 0af35bc; reproduced independently in review.
- **Tests.** `tests/test_mms_gradients.py::test_wall_layer[FETETRAHEDRON-cell-green-gauss]`
  and `[FETETRAHEDRON-cell-green-gauss-corrected]` (expected `AccuracyError`);
  `test_known_deficiency_nv44_bounded` keeps the errors within 1.25 times the
  recorded ones.
- **Control.** The same test on bricks, polyhedra, and with `least-squares` on the
  tetrahedra, which pass.
- **Note.** Plain Green–Gauss being inconsistent on skewed tetrahedra may be a
  limitation of the method to document rather than a defect of the
  implementation; `auto` already chooses least-squares for cell values here.
