"""Gradients checked by manufactured solutions and by exact relations.

Two kinds of check, neither of which takes its expected value from tecio:

**Relations** hold for any field, exactly up to rounding, because every method is a
linear operator built from the geometry: linearity in the values, a constant adds
nothing, translating the grid changes nothing, rotating it rotates the gradient,
scaling it by s divides the gradient by s, and renumbering the nodes and cells
renumbers the result. A wrong weight, a swapped axis, a stale cache or an index mixed
up between nodes and cells breaks one of them.

**Manufactured solutions** compare with the exact gradient of a closed-form field
(:mod:`numerical_reference`): the degree each method's documentation promises to
reproduce exactly, the order of convergence under refinement, and a steep wall layer
on a stretched grid. Cell-centered values are taken at the exact centroids, computed
from tetrahedra, never from tecio.

Tests marked ``xfail(strict=True, raises=AccuracyError)`` specify accuracy the
package does not reach yet; each names its entry in ``docs/dev/verification-backlog.md``.
Only a computed, finite result outside its bound raises :class:`AccuracyError`: an
exception, a wrong shape or a NaN still fails. A fix turns them into unexpected
passes, which fail the run until the marker is removed, and unmarked bounds keep the
known errors from growing meanwhile.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import mesh_cases as mc
import numerical_reference as nr
import numpy as np
import pytest

EPS = np.finfo(float).eps


class AccuracyError(AssertionError):
    """A gradient computed, of the right shape and finite, misses its accuracy bound.

    The only failure a known numerical deficiency may be expected to raise:
    ``xfail(strict=True, raises=AccuracyError)`` still fails on an exception,
    a wrong shape or a non-finite value.
    """


def _require(failures: list[str]) -> None:
    """Raise :class:`AccuracyError` listing every bound missed, if any."""
    if failures:
        raise AccuracyError("; ".join(failures))


#: Methods by zone kind and location; "element" on cell values averages them to the
#: nodes first, which is linear but not exact.
NODAL = {"ORDERED": ["differences", "element", "least-squares"]}
NODAL_FE = ["element", "least-squares"]
CELL = {
    "ORDERED": [
        "differences",
        "element",
        "least-squares",
        "green-gauss",
        "green-gauss-corrected",
    ]
}
CELL_FE = ["element", "least-squares", "green-gauss", "green-gauss-corrected"]


def _methods(kind: str, location: str) -> list[str]:
    if location == "nodal":
        return NODAL.get(kind, NODAL_FE)
    return CELL.get(kind, CELL_FE)


#: Every (kind, location, method) the package accepts for volume cells.
COMBOS = [
    pytest.param(kind, loc, method, id=f"{kind}-{loc}-{method}")
    for kind in mc.KINDS
    for loc in ("nodal", "cell")
    for method in _methods(kind, loc)
]


def _gradient(
    case: mc.Case, values: np.ndarray, location: str, method: str
) -> np.ndarray:
    """The gradient of *values* at *location*, rows in the zone's flat order.

    The whole result is checked before a test selects components or regions of it:
    one row per node or cell, three components, every value finite. These are
    plain assertions, never :class:`AccuracyError`, so an expected failure of
    accuracy cannot hide them.
    """
    case.set("q", values, location)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a NaN warning would hide a degenerate case
        grad = mc.components(case.zone.gradient("q", method=method))
    rows = len(case.points) if location == "nodal" else len(case.volumes)
    assert grad.shape == (rows, 3), f"gradient shape {grad.shape}, want {(rows, 3)}"
    bad = ~np.isfinite(grad)
    assert not bad.any(), f"{int(bad.sum())} non-finite gradient components"
    return grad


def _rounding(case: mc.Case, values: np.ndarray, grad: np.ndarray) -> float:
    """A bound on rounding in a gradient: ``C·ε·(|f|/h + |x|·|∇f|/h)``.

    A gradient divides differences of values, and of coordinates, by spacings, so its
    rounding grows with both over the smallest spacing h, not with the result alone.
    """
    corners = case.points[case.tets.reshape(-1, 4)]
    edges = np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=-1)
    h = edges[edges > 0].min()
    size = np.abs(case.points).max()
    return 1e3 * EPS * (np.abs(values).max() + size * np.abs(grad).max()) / h


def _assert_close(got: np.ndarray, want: np.ndarray, atol: float) -> None:
    assert got.shape == want.shape
    assert np.isfinite(got).all(), "non-finite gradient"
    err, row = nr.max_error(got, want)
    assert err <= atol, f"error {err:.3e} > {atol:.3e} at row {row}"


#: The grid of the relations: curved grid lines and warped faces, nothing aligned.
def _curved() -> np.ndarray:
    return mc.annulus((5, 6, 4), warp=0.15)


# ======================================================================================
# Relations, for any field
# ======================================================================================


@pytest.mark.parametrize(("kind", "location", "method"), COMBOS)
class TestRelations:
    """Exact relations of every method, on a curved grid with warped faces."""

    def _setup(self, kind: str, location: str) -> tuple[mc.Case, np.ndarray]:
        case = mc.build(kind, _curved())
        return case, case.sample(nr.trig(), location)

    def test_linear_in_the_values(self, kind: str, location: str, method: str) -> None:
        """``∇(2f − 3g) = 2∇f − 3∇g`` for any f and g."""
        case, f = self._setup(kind, location)
        g = case.sample(nr.quadratic(), location)
        grad_f = _gradient(case, f, location, method)
        grad_g = _gradient(case, g, location, method)
        combined = _gradient(case, 2 * f - 3 * g, location, method)
        want = 2 * grad_f - 3 * grad_g
        _assert_close(combined, want, _rounding(case, 2 * f - 3 * g, want))

    def test_constant_adds_nothing(self, kind: str, location: str, method: str) -> None:
        """``∇(f + c) = ∇f``."""
        case, f = self._setup(kind, location)
        want = _gradient(case, f, location, method)
        got = _gradient(case, f + 7.25, location, method)
        _assert_close(got, want, _rounding(case, f + 7.25, want))

    def test_translation(self, kind: str, location: str, method: str) -> None:
        """Moving the grid, values unchanged, leaves the gradient unchanged."""
        case, f = self._setup(kind, location)
        want = _gradient(case, f, location, method)
        moved = mc.build(kind, _curved() + np.array([10.3, -7.1, 4.2]))
        got = _gradient(moved, f, location, method)
        _assert_close(got, want, _rounding(moved, f, want))

    def test_rotation(self, kind: str, location: str, method: str) -> None:
        """Rotating the grid, values unchanged, rotates the gradient: ``R∇f``."""
        case, f = self._setup(kind, location)
        rot = nr.rotation((1.0, 2.0, 3.0), 0.7)
        want = _gradient(case, f, location, method) @ rot.T
        turned = mc.build(kind, _curved() @ rot.T)
        got = _gradient(turned, f, location, method)
        _assert_close(got, want, _rounding(turned, f, want))

    @pytest.mark.parametrize("scale", [1e-3, 1e3])
    def test_scaling(self, kind: str, location: str, method: str, scale: float) -> None:
        """Scaling the grid by s, values unchanged, divides the gradient by s."""
        case, f = self._setup(kind, location)
        want = _gradient(case, f, location, method) / scale
        scaled = mc.build(kind, _curved() * scale)
        got = _gradient(scaled, f, location, method)
        _assert_close(got, want, _rounding(scaled, f, want))

    def test_renumbering(self, kind: str, location: str, method: str) -> None:
        """Renumbering the nodes and shuffling the cells permutes the gradient."""
        if kind == "ORDERED":
            pytest.skip("an ordered zone's numbering is its grid")
        case, f = self._setup(kind, location)
        want = _gradient(case, f, location, method)
        other, nodes, cells = mc.renumbered(case, seed=11)
        order = nodes if location == "nodal" else cells
        got = _gradient(other, f.reshape(-1)[order], location, method)
        _assert_close(got, want[order], _rounding(other, f, want))


@pytest.mark.parametrize("location", ["nodal", "cell"])
def test_same_cells_same_gradient(location: str) -> None:
    """The same bricks as an ordered, a brick and a polyhedral zone agree.

    Only ``differences`` is particular to ordered zones; every other method sees the
    same cells and must give the same numbers.
    """
    grid = _curved()
    cases = {
        kind: mc.build(kind, grid) for kind in ("ORDERED", "FEBRICK", "FEPOLYHEDRON")
    }
    f = cases["FEBRICK"].sample(nr.trig(), location)
    for method in _methods("FEBRICK", location):
        results = {}
        for kind, case in cases.items():
            shape = case.node_shape if location == "nodal" else case.cell_shape
            results[kind] = _gradient(case, f.reshape(shape), location, method)
        want = results["FEBRICK"]
        for kind in ("ORDERED", "FEPOLYHEDRON"):
            _assert_close(results[kind], want, _rounding(cases[kind], f, want))


# ======================================================================================
# Manufactured solutions: what each method reproduces exactly
# ======================================================================================

#: Grids for exactness. Cell values are put at the centroids tecio documents, of
#: cells split about the means of their corners, which warped faces have too.
GRIDS: dict[str, Callable[[], np.ndarray]] = {
    "box": lambda: mc.box((5, 6, 7), hi=(2.0, 1.0, 0.5)),
    "sheared": lambda: mc.sheared(mc.box(5)),
    "annulus": lambda: mc.annulus((5, 6, 4)),
    "warped": lambda: mc.annulus((5, 6, 4), warp=0.15),
    "jittered": lambda: mc.jittered(mc.box(6), 0.35, seed=3),
}


def _exact_for_linear(kind: str, location: str, method: str, grid: str) -> bool:
    """Whether the documentation promises a linear field exactly here."""
    if location == "nodal":
        return True  # differences, element and least-squares, any cells
    if method in ("least-squares", "green-gauss-corrected", "differences"):
        return True
    if method == "green-gauss":
        # Exact where neighbors' centroids line up through their face's centroid
        return grid == "box" and kind in ("ORDERED", "FEBRICK", "FEPOLYHEDRON")
    return False  # element on cell values: averaged to the nodes first


LINEAR_CASES = [
    pytest.param(kind, loc, method, grid, id=f"{grid}-{kind}-{loc}-{method}")
    for grid in GRIDS
    for kind in mc.KINDS
    for loc in ("nodal", "cell")
    for method in _methods(kind, loc)
    if _exact_for_linear(kind, loc, method, grid)
]


@pytest.mark.parametrize(("kind", "location", "method", "grid"), LINEAR_CASES)
def test_linear_field_exact(kind: str, location: str, method: str, grid: str) -> None:
    """Every method the documentation calls exact for a linear field is, everywhere.

    The gradient ``(1.5, −2, 0.75)`` has unequal components, so a swapped axis shows;
    boundary nodes and cells are included.
    """
    field = nr.linear()
    case = mc.build(kind, GRIDS[grid]())
    values = case.sample(field, location)
    want = field.gradient(case.where(location))
    got = _gradient(case, values, location, method)
    _assert_close(got, want, _rounding(case, values, want))


@pytest.mark.parametrize("location", ["nodal", "cell"])
@pytest.mark.parametrize("grid", ["box", "sheared"])
def test_differences_exact_for_quadratic(grid: str, location: str) -> None:
    """``differences`` reproduces a quadratic on a uniform grid, at the boundary too.

    The sheared grid is a uniform grid under a linear map, so a quadratic in space is
    one in the indices. A cubic is the control: it must not come out exact.
    """
    case = mc.build("ORDERED", GRIDS[grid]())
    for field, exact in ((nr.quadratic(), True), (nr.cubic(), False)):
        values = case.sample(field, location)
        want = field.gradient(case.where(location))
        got = _gradient(case, values, location, "differences")
        tol = _rounding(case, values, want)
        if exact:
            _assert_close(got, want, tol)
        else:
            assert nr.max_error(got, want)[0] > 1e6 * tol


#: Finer grids for the divergence theorem, so a bump fits clear of the boundary.
DIVERGENCE_GRIDS: dict[str, Callable[[], np.ndarray]] = {
    "box": lambda: mc.box((9, 10, 11), hi=(2.0, 1.0, 0.5)),
    "sheared": lambda: mc.sheared(mc.box(9)),
    "annulus": lambda: mc.annulus((9, 11, 9)),
    "warped": lambda: mc.annulus((9, 11, 9), warp=0.15),
    "jittered": lambda: mc.jittered(mc.box(10), 0.35, seed=3),
}


def _clear_of_boundary(case: mc.Case, grid: np.ndarray) -> np.ndarray:
    """The cells that are neither at the boundary nor share a node with one there.

    A boundary cell's fit uses the cells sharing a node with it, so a field that is
    linear on all the others reaches the boundary faces exactly.
    """
    shape = grid.shape[:3]
    index = np.indices(shape).reshape(3, -1).T
    near = ((index == 0) | (index == np.array(shape) - 1)).any(axis=1)
    nodes_of = case.tets.reshape(len(case.tets), -1)
    touched = near[nodes_of].any(axis=1)  # the boundary cells
    near = near.copy()
    near[nodes_of[touched].ravel()] = True
    return ~near[nodes_of].any(axis=1)


#: Plain Green–Gauss takes a warped boundary face's value at its centroid, which is
#: not the face integral of a linear field (documented), so the identity needs the
#: boundary faces planar there; jitter moves only inner nodes and keeps them planar.
DIVERGENCE = [
    pytest.param(method, kind, grid, id=f"{method}-{kind}-{grid}")
    for method in ("green-gauss", "green-gauss-corrected")
    for kind in mc.KINDS
    for grid in DIVERGENCE_GRIDS
    if not (method == "green-gauss" and grid == "warped")
]


@pytest.mark.parametrize(("method", "kind", "grid"), DIVERGENCE)
def test_green_gauss_divergence_theorem(kind: str, grid: str, method: str) -> None:
    """``Σ V_c ∇φ_c = ∮ φ n dA``: the face fluxes cancel between cells.

    The field is linear plus a smooth bump that is zero on the boundary cells and
    those sharing a node with them, so the boundary faces, and the fits that extrapolate to
    them, see a linear field, which both variants reproduce exactly; the boundary
    integral is then ``∇φ_linear · V``. Whatever the error inside, as for plain
    Green–Gauss on tetrahedra, the face terms of neighbors must cancel: a face lost,
    counted twice or turned the wrong way breaks this.
    """
    field = nr.linear()
    points = DIVERGENCE_GRIDS[grid]()
    case = mc.build(kind, points)
    pts = case.centroids
    inside = _clear_of_boundary(case, points)
    assert inside.any()
    centre = pts[inside].mean(axis=0)
    radius = 0.95 * np.linalg.norm(pts[~inside] - centre, axis=1).min()
    bump = nr.bump(pts, centre, radius, 2.0)
    assert np.count_nonzero(bump) > 8, "the bump must reach some cells"
    values = (field(pts) + bump).reshape(case.cell_shape)
    got = _gradient(case, values, "cell", method)
    total = (case.volumes[:, None] * got).sum(axis=0)
    want = np.asarray([1.5, -2.0, 0.75]) * case.volumes.sum()
    scale = _rounding(case, values, got) * case.volumes.sum() * np.sqrt(len(got))
    np.testing.assert_allclose(total, want, rtol=0, atol=scale)


# ======================================================================================
# Manufactured solutions: convergence
# ======================================================================================


def _errors(
    kind: str, location: str, method: str, grid: Callable[[int], np.ndarray], sizes
) -> list[float]:
    field = nr.trig()
    errors = []
    for n in sizes:
        case = mc.build(kind, grid(n))
        values = case.sample(field, location)
        got = _gradient(case, values, location, method)
        errors.append(nr.max_error(got, field.gradient(case.where(location)))[0])
    return errors


def _expected_order(method: str) -> float:
    """The order the method must reach in the maximum norm, boundary included.

    Second order for ``differences``, first for the rest; the bounds leave room for
    the coarse grids not being in the asymptotic range yet (cell values on 6 and 12
    cells a side reach 1.64, then 1.87).
    """
    return 1.5 if method == "differences" else 0.8


CONVERGENCE = [
    pytest.param(kind, loc, method, id=f"{kind}-{loc}-{method}")
    for kind in ("ORDERED", "FETETRAHEDRON", "prisms", "FEPOLYHEDRON")
    for loc in ("nodal", "cell")
    for method in _methods(kind, loc)
    if method != "element" or loc == "nodal"
]

_GG_TETS = pytest.mark.xfail(
    strict=True,
    raises=AccuracyError,
    reason="NV-43: plain green-gauss on tetrahedra does not converge (order ≈ 0)",
)


def _marked(params: list, marks: dict) -> list:
    out = []
    for p in params:
        mark = marks.get(p.id)
        out.append(pytest.param(*p.values, id=p.id, marks=mark) if mark else p)
    return out


_CONVERGENCE_MARKS = {"FETETRAHEDRON-cell-green-gauss": _GG_TETS}


#: Plain Green–Gauss on tetrahedra (NV-43): maximum errors when recorded, by grid,
#: at 7, 13 and 25 nodes a side. Measured on 0af35bc and reproduced in review.
_NV43_RECORDED = {
    "box": [0.7003, 0.7180, 0.7261],
    "annulus": [0.7784, 0.7950, 0.8140],
}


def _bound_known(case_id: str, grid: str, errors: list[float]) -> None:
    """Hold a known deficiency to 1.25 times its recorded errors, at every level.

    An ordinary assertion, not :class:`AccuracyError`: the expected failure of the
    accuracy check must not hide a deterioration of the known error.
    """
    if case_id != "FETETRAHEDRON-cell-green-gauss":
        return
    recorded = _NV43_RECORDED[grid][: len(errors)]
    for err, known in zip(errors, recorded, strict=True):
        assert err <= 1.25 * known, f"NV-43 errors {errors}, recorded {recorded}"


def _require_order(errors: list[float], order: np.ndarray, method: str) -> None:
    low = order < _expected_order(method)
    _require(
        [f"order {order} below {_expected_order(method)}, errors {errors}"]
        if low.any()
        else []
    )


@pytest.mark.parametrize(
    ("kind", "location", "method"), _marked(CONVERGENCE, _CONVERGENCE_MARKS)
)
def test_consistent(kind: str, location: str, method: str) -> None:
    """Halving the spacing reduces the error of a smooth field, everywhere.

    The smallest property of any gradient reconstruction: on the box at 7 and 13
    nodes a side, the trigonometric field's maximum error, boundary included, must
    fall at least at the order :func:`_expected_order` gives.
    """
    errors = _errors(kind, location, method, mc.box, (7, 13))
    _bound_known(f"{kind}-{location}-{method}", "box", errors)
    _require_order(errors, nr.observed_order((1 / 6, 1 / 12), errors), method)


@pytest.mark.sweep
@pytest.mark.parametrize("grid", ["box", "annulus"])
@pytest.mark.parametrize(
    ("kind", "location", "method"), _marked(CONVERGENCE, _CONVERGENCE_MARKS)
)
def test_order_of_accuracy(kind: str, location: str, method: str, grid: str) -> None:
    """The observed order over three refinements, on a straight and a curved grid."""
    make = mc.box if grid == "box" else (lambda n: mc.annulus((n, n, n)))
    errors = _errors(kind, location, method, make, (7, 13, 25))
    _bound_known(f"{kind}-{location}-{method}", grid, errors)
    _require_order(errors, nr.observed_order((1 / 6, 1 / 12, 1 / 24), errors), method)


# ======================================================================================
# Manufactured solutions: a wall layer on a stretched grid
# ======================================================================================

DELTA = 1e-2
#: First spacings: the cells flatten from 160:1 to 320:1 at the wall.
FIRST = (DELTA / 20, DELTA / 40)


def _layer_groups(
    case: mc.Case, location: str, first: float
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Where to compare, away from the side walls, by the mesh's own layers.

    Nodes are on the wall (z = 0), on the first layer's top (z = h0, the grid's
    second node plane) or beyond it, z < 3δ. Cells are picked by their nodes, not by
    the height of their centroids, which differ within one layer of tetrahedra:
    those with a face on the wall (three distinct wall nodes or more), every cell of
    the first layer (all nodes on the wall or the first layer's top), and the cells
    beyond it with centroids below 3δ.
    """
    z = case.points[:, 2]
    layer = np.full(len(z), 2)
    layer[z == first] = 1
    layer[z == 0.0] = 0
    if location == "nodal":
        pts = case.points
        groups = {
            "wall nodes": layer == 0,
            "first-layer nodes": layer == 1,
            "nodes beyond": (layer == 2) & (z < 3 * DELTA),
        }
    else:
        pts = case.centroids
        nodes = case.tets.reshape(len(case.tets), -1)
        on_wall = np.array([len(set(row[layer[row] == 0])) for row in nodes])
        in_first = (layer[nodes] <= 1).all(axis=1)
        groups = {
            "wall-face cells": on_wall >= 3,
            "first-layer cells": in_first,
            "cells beyond": ~in_first & (pts[:, 2] < 3 * DELTA),
        }
    away = (pts[:, 0] > 0.15) & (pts[:, 0] < 0.85)
    away &= (pts[:, 1] > 0.15) & (pts[:, 1] < 0.85)
    groups = {name: mask & away for name, mask in groups.items()}
    for name, mask in groups.items():
        assert mask.any(), f"no {name}"
    return pts, groups


def _layer_errors(kind: str, location: str, method: str) -> dict[str, list[float]]:
    """Each group's maximum error of ∂f/∂z, over the wall slope, at each spacing.

    The error is against the exact derivative at each node or centroid; the scale is
    the largest exact slope at the wall under the compared region, ``max|cos πx sin
    πy|/δ``.
    """
    field = nr.boundary_layer(DELTA)
    errors: dict[str, list[float]] = {}
    for first in FIRST:
        case = mc.build(kind, mc.stretched(9, mc.wall_layers(first, 1.2, 30)))
        values = case.sample(field, location)
        got = _gradient(case, values, location, method)[:, 2]
        pts, groups = _layer_groups(case, location, first)
        want = field.gradient(pts)[:, 2]
        under = pts[np.any(list(groups.values()), axis=0)].copy()
        under[:, 2] = 0.0
        scale = np.abs(field.gradient(under)[:, 2]).max()
        for name, mask in groups.items():
            err = np.abs(got[mask] - want[mask]).max() / scale
            errors.setdefault(name, []).append(float(err))
    return errors


LAYER = [
    pytest.param(kind, loc, method, id=f"{kind}-{loc}-{method}")
    for kind in ("ORDERED", "FEBRICK", "FETETRAHEDRON", "FEPOLYHEDRON")
    for loc in ("nodal", "cell")
    for method in _methods(kind, loc)
    if method != "element"
]

_NV44 = pytest.mark.xfail(
    strict=True,
    raises=AccuracyError,
    reason="NV-44: green-gauss on flat tetrahedra, error grows with aspect ratio",
)
_LAYER_MARKS = {
    "FETETRAHEDRON-cell-green-gauss": _NV44,
    "FETETRAHEDRON-cell-green-gauss-corrected": _NV44,
}


@pytest.mark.parametrize(("kind", "location", "method"), _marked(LAYER, _LAYER_MARKS))
def test_wall_layer(kind: str, location: str, method: str) -> None:
    """``1 − exp(−z/δ)·cos(πx)·sin(πy)`` with δ = 0.01 on cells up to 320:1.

    At the first spacings δ/20 and δ/40, the tangential spacing fixed at 1/8, the
    error of ∂f/∂z relative to the wall slope is:

    - at most 5 % on the wall and in the first layer, and halving the first spacing
      reduces it at least to 0.65 times (first order across the layer);
    - at most 1 % beyond the first layer, and not larger after halving it: flatter
      cells must not make a consistent method worse.

    Every bound is checked at both spacings before the test fails, so its message
    shows a deterioration with aspect ratio as well as an error too large.
    """
    errors = _layer_errors(kind, location, method)
    failures = []
    for name, (coarse, fine) in errors.items():
        beyond = name.endswith("beyond")
        bound = 0.01 if beyond else 0.05
        for first, err in zip(("δ/20", "δ/40"), (coarse, fine), strict=True):
            if err > bound:
                failures.append(f"{name} at {first}: {err:.2%} > {bound:.0%}")
        ratio = 1.05 if beyond else 0.65
        if fine > ratio * coarse:
            failures.append(
                f"{name}: {coarse:.2%} → {fine:.2%} after halving, above ×{ratio}"
            )
    _require(failures)


# ======================================================================================
# Known deficiencies must not get worse while they are open
# ======================================================================================

#: The errors measured when each deficiency was recorded (0af35bc); a bound of
#: 1.25 times these catches a substantial deterioration before the method is fixed.
_KNOWN = {
    "NV-44 FETETRAHEDRON-cell-green-gauss": {
        "wall-face cells": [2.093, 4.235],
        "first-layer cells": [3.414, 6.766],
        "cells beyond": [2.910, 5.915],
    },
    "NV-44 FETETRAHEDRON-cell-green-gauss-corrected": {
        "wall-face cells": [0.4965, 1.020],
        "first-layer cells": [0.4965, 1.020],
        "cells beyond": [0.2230, 0.3847],
    },
}


def test_known_deficiency_nv43_bounded() -> None:
    """Plain Green–Gauss on tetrahedra: no worse than recorded, at 7 and 13 nodes.

    Unmarked, so it runs without ``--run-sweeps``; the convergence tests apply the
    same bound at every level they compute, 25 nodes and the annulus included.
    """
    errors = _errors("FETETRAHEDRON", "cell", "green-gauss", mc.box, (7, 13))
    _bound_known("FETETRAHEDRON-cell-green-gauss", "box", errors)


@pytest.mark.parametrize("method", ["green-gauss", "green-gauss-corrected"])
def test_known_deficiency_nv44_bounded(method: str) -> None:
    """Green–Gauss on flat tetrahedra: no worse than recorded, group by group."""
    known = _KNOWN[f"NV-44 FETETRAHEDRON-cell-{method}"]
    errors = _layer_errors("FETETRAHEDRON", "cell", method)
    assert errors.keys() == known.keys()
    for name, values in errors.items():
        for err, recorded in zip(values, known[name], strict=True):
            assert err <= 1.25 * recorded, f"{name}: {values} vs recorded {known[name]}"


# ======================================================================================
# The corrected Green–Gauss face value, from two cells with different gradients
# ======================================================================================


def _two_cells(spread: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    """The face terms of one inner face seen from both its cells.

    Cell 0 meets the face a quarter of the way to cell 1, ``t = 1/4`` from its side
    and ``3/4`` from the other; the values are equal, the gradients ``(2, 0, 0)`` and
    ``(6, 0, 0)``, and the face centroid lies one unit in x from the point at *t*.
    """
    from tecio._gradients import Geometry, _face_terms, _Faces

    zero = np.zeros((2, 3))
    geometry = Geometry(
        measure=np.ones(2),
        ref=np.zeros(2, dtype=np.int64),
        local=zero,
        cell=np.array([0, 1]),
        spread=spread,
    )
    unit_x = np.array([[1.0, 0, 0], [1.0, 0, 0]])
    faces = _Faces(
        inner=np.array([True, True]),
        across=np.array([1, 0]),
        t=np.array([0.25, 0.75]),
        to_face=zero,
        skew=unit_x,
        skew_across=unit_x,
        unknown=np.zeros(2, dtype=bool),
    )
    gradient = np.array([[2.0, 0, 0], [6.0, 0, 0]])
    return _face_terms(geometry, faces, np.array([5.0, 5.0]), gradient, True)


def test_corrected_face_value_weights_each_gradient_by_its_own_side() -> None:
    """The skewness correction is ``(1 − t)·∇φ_own + t·∇φ_across`` at the offset.

    From cell 0: ``0.75·2 + 0.25·6 = 3``; from cell 1: ``0.25·6 + 0.75·2 = 3``. The
    weights swapped give 5 from both sides, which still agree, so neither a shared
    face value nor conservation could tell; linear fields cannot either, their
    gradients being equal.
    """
    jump, warped = _two_cells(None)
    np.testing.assert_allclose(jump, [3.0, 3.0], rtol=0, atol=1e-15)
    assert warped is None


def test_warped_face_term_weights_each_gradient_by_its_own_side() -> None:
    """The warped-face term is the face's spread times the interpolated gradient.

    The spread is opposite from the two sides, its xx entry 1 from cell 0: the term
    is ``(3, 0, 0)`` and ``(−3, 0, 0)``; swapped weights give ±5.
    """
    spread = np.zeros((2, 3, 3))
    spread[0, 0, 0] = 1.0
    spread[1] = -spread[0]
    _, warped = _two_cells(spread)
    assert warped is not None
    np.testing.assert_allclose(warped, [[3.0, 0, 0], [-3.0, 0, 0]], rtol=0, atol=1e-15)
