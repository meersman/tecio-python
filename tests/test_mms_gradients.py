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

Tests marked ``xfail(strict=True)`` specify behavior the package does not have yet;
each names its entry in ``docs/dev/verification-backlog.md``. A fix turns them into
unexpected passes, which fail the run until the marker is removed.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import mesh_cases as mc
import numerical_reference as nr
import numpy as np
import pytest

EPS = np.finfo(float).eps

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
    """The gradient of *values* at *location*, rows in the zone's flat order."""
    case.set("q", values, location)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a NaN warning would hide a degenerate case
        return mc.components(case.zone.gradient("q", method=method))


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
    reason="NV-43: plain green-gauss on tetrahedra does not converge (order ≈ 0)",
)


def _marked(params: list, marks: dict) -> list:
    out = []
    for p in params:
        mark = marks.get(p.id)
        out.append(pytest.param(*p.values, id=p.id, marks=mark) if mark else p)
    return out


_CONVERGENCE_MARKS = {"FETETRAHEDRON-cell-green-gauss": _GG_TETS}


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
    order = nr.observed_order((1 / 6, 1 / 12), errors)
    assert order[0] >= _expected_order(method), f"errors {errors}, order {order}"


@pytest.mark.sweep
@pytest.mark.parametrize("grid", ["box", "annulus"])
@pytest.mark.parametrize(
    ("kind", "location", "method"), _marked(CONVERGENCE, _CONVERGENCE_MARKS)
)
def test_order_of_accuracy(kind: str, location: str, method: str, grid: str) -> None:
    """The observed order over three refinements, on a straight and a curved grid."""
    make = mc.box if grid == "box" else (lambda n: mc.annulus((n, n, n)))
    errors = _errors(kind, location, method, make, (7, 13, 25))
    order = nr.observed_order((1 / 6, 1 / 12, 1 / 24), errors)
    assert (order >= _expected_order(method)).all(), f"errors {errors}, order {order}"


# ======================================================================================
# Manufactured solutions: a wall layer on a stretched grid
# ======================================================================================

DELTA = 1e-2


def _layer_case(kind: str, location: str, first: float) -> tuple[mc.Case, np.ndarray]:
    case = mc.build(kind, mc.stretched(9, mc.wall_layers(first, 1.2, 30)))
    return case, case.sample(nr.boundary_layer(DELTA), location)


LAYER = [
    pytest.param(kind, loc, method, id=f"{kind}-{loc}-{method}")
    for kind in ("ORDERED", "FEBRICK", "FETETRAHEDRON", "FEPOLYHEDRON")
    for loc in ("nodal", "cell")
    for method in _methods(kind, loc)
    if method != "element"
]

_GG_TETS_LAYER = {
    "FETETRAHEDRON-cell-green-gauss": pytest.mark.xfail(
        strict=True,
        reason="NV-44: green-gauss on flat tetrahedra, error grows with aspect ratio",
    ),
    "FETETRAHEDRON-cell-green-gauss-corrected": pytest.mark.xfail(
        strict=True,
        reason="NV-44: green-gauss-corrected on flat tetrahedra, error grows with "
        "aspect ratio",
    ),
}


@pytest.mark.parametrize(("kind", "location", "method"), _marked(LAYER, _GG_TETS_LAYER))
def test_wall_layer(kind: str, location: str, method: str) -> None:
    """``1 − exp(−z/δ)·cos(πx)·sin(πy)`` with δ = 0.01 on cells up to 1250:1.

    With the first spacing δ/20, then δ/40 (the tangential spacing fixed at 1/8):

    - The wall-normal derivative at the wall, away from the side walls, is within
      5 % of ``cos(πx)·sin(πy)/δ``.
    - Refining across the layer only does not increase the error of the wall-normal
      derivative anywhere in the layer, ``z < 3δ``: the cells grow flatter, and a
      method that is consistent must not get worse for it.
    """
    field = nr.boundary_layer(DELTA)
    in_layer_errors = []
    for first in (DELTA / 20, DELTA / 40):
        case, values = _layer_case(kind, location, first)
        pts = case.where(location)
        got = _gradient(case, values, location, method)[:, 2]
        want = field.gradient(pts)[:, 2]
        away = (
            (pts[:, 0] > 0.15)
            & (pts[:, 0] < 0.85)
            & (pts[:, 1] > 0.15)
            & (pts[:, 1] < 0.85)
        )
        wall = away & (pts[:, 2] <= pts[:, 2].min() + 1e-15)
        layer = away & (pts[:, 2] < 3 * DELTA)
        scale = np.abs(want[wall]).max()
        assert np.abs(got[wall] - want[wall]).max() <= 0.05 * scale
        in_layer_errors.append(np.abs(got[layer] - want[layer]).max() / scale)
    assert in_layer_errors[1] <= in_layer_errors[0] * 1.05, in_layer_errors
