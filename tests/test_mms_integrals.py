"""Integrals checked by manufactured solutions and by exact relations.

The documentation of :meth:`tecio.Dataset.integrate` states its rule: nodal values
are integrated linearly over the tetrahedra of each cell, split about the mean of its
corners, exact for a field linear in space; cell-centered values are multiplied by
:meth:`Zone.cell_measures <tecio.Zone.cell_measures>`; ``method="simpson"`` is fourth
order on rectilinear ordered grids. The expected values here come from closed-form
fields and from geometry computed without tecio (:mod:`numerical_reference`).
"""

from __future__ import annotations

import mesh_cases as mc
import numerical_reference as nr
import numpy as np
import pytest

GRIDS = {
    "box": lambda: mc.box((5, 6, 7), hi=(2.0, 1.0, 0.5)),
    "sheared": lambda: mc.sheared(mc.box(5)),
    "annulus": lambda: mc.annulus((5, 6, 4)),
    "warped": lambda: mc.annulus((5, 6, 4), warp=0.15),
    "jittered": lambda: mc.jittered(mc.box(6), 0.35, seed=3),
}
CASES = [
    pytest.param(kind, grid, id=f"{grid}-{kind}") for grid in GRIDS for kind in mc.KINDS
]


def _integral(
    case: mc.Case, values: np.ndarray | None, location: str = "nodal"
) -> float:
    if values is None:
        return float(case.ds.integrate(zones=[0]))
    case.set("q", values, location)
    return float(case.ds.integrate("q", zones=[0]))


def _tol(case: mc.Case, magnitude: float) -> float:
    return 1e3 * np.finfo(float).eps * magnitude * len(case.volumes)


@pytest.mark.parametrize(("kind", "grid"), CASES)
def test_volume(kind: str, grid: str) -> None:
    """The volume is the sum of the cells split about their corner means."""
    case = mc.build(kind, GRIDS[grid]())
    want = case.volumes.sum()
    assert abs(_integral(case, None) - want) <= _tol(case, want)


@pytest.mark.parametrize(("kind", "grid"), CASES)
def test_linear_field_exact(kind: str, grid: str) -> None:
    """A nodal linear field integrates exactly: its value at the centroid times V.

    Over each tetrahedron of the split a linear field averages to its centroid
    value, so the whole integral is ``Σ V_c f(x_c)`` with the documented centroids,
    curved and warped cells included.
    """
    field = nr.linear()
    case = mc.build(kind, GRIDS[grid]())
    want = float((case.volumes * field(case.centroids)).sum())
    got = _integral(case, case.sample(field, "nodal"))
    assert abs(got - want) <= _tol(case, abs(want) + case.volumes.sum())


@pytest.mark.parametrize(("kind", "grid"), CASES)
def test_cell_values_times_measures(kind: str, grid: str) -> None:
    """Cell-centered values integrate as ``Σ V_c φ_c``, any values."""
    case = mc.build(kind, GRIDS[grid]())
    values = np.random.default_rng(5).uniform(-1, 2, len(case.volumes))
    want = float((case.volumes * values).sum())
    got = _integral(case, values.reshape(case.cell_shape), "cell")
    assert abs(got - want) <= _tol(case, np.abs(values).max() * case.volumes.sum())


@pytest.mark.parametrize(("kind", "grid"), CASES)
@pytest.mark.parametrize("location", ["nodal", "cell"])
def test_rigid_motion_and_renumbering(kind: str, grid: str, location: str) -> None:
    """Moving the grid rigidly, values unchanged, or renumbering, keeps the integral."""
    field = nr.trig()
    case = mc.build(kind, GRIDS[grid]())
    values = case.sample(field, location)
    want = _integral(case, values, location)
    tol = _tol(case, np.abs(values).max() * case.volumes.sum())
    rot = nr.rotation((1.0, -2.0, 0.5), 1.1)
    moved = mc.build(kind, GRIDS[grid]() @ rot.T + np.array([3.0, -1.0, 7.0]))
    assert abs(_integral(moved, values, location) - want) <= tol
    if kind != "ORDERED":
        other, nodes, cells = mc.renumbered(case, seed=4)
        order = nodes if location == "nodal" else cells
        flat = values.reshape(-1)[order]
        assert abs(_integral(other, flat, location) - want) <= tol


@pytest.mark.parametrize("kind", [k for k in mc.KINDS if k != "FEMIXED-hex"])
def test_additive_over_a_split(kind: str) -> None:
    """The integral over a grid is the sum over two grids that share a plane of it.

    FEMIXED-hex is left out: it chooses its bricks and prisms by the grid's own
    index range, so its halves are not the same cells as the whole.
    """
    field = nr.trig()
    grid = mc.annulus((7, 6, 5), warp=0.15)
    total = mc.build(kind, grid)
    want = _integral(total, total.sample(field, "nodal"))
    parts = [mc.build(kind, grid[:4]), mc.build(kind, grid[3:])]
    got = sum(_integral(p, p.sample(field, "nodal")) for p in parts)
    assert abs(got - want) <= _tol(total, abs(want) + total.volumes.sum())


def _box_errors(
    kind: str, location: str, sizes, method: str = "trapezoid"
) -> list[float]:
    field = nr.trig()
    want = field.box_integral((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    errors = []
    for n in sizes:
        case = mc.build(kind, mc.box(n))
        case.set("q", case.sample(field, location), location)
        errors.append(
            abs(float(case.ds.integrate("q", zones=[0], method=method)) - want)
        )
    return errors


@pytest.mark.parametrize("location", ["nodal", "cell"])
@pytest.mark.parametrize("kind", mc.KINDS)
def test_second_order(kind: str, location: str) -> None:
    """Linear over tetrahedra, or the midpoint rule, converges at second order."""
    errors = _box_errors(kind, location, (7, 13))
    order = nr.observed_order((1 / 6, 1 / 12), errors)
    assert order[0] >= 1.8, f"errors {errors}, order {order}"


def test_simpson_exact_for_cubics() -> None:
    """Simpson's rule on a uniform ordered grid, odd node counts, is exact for cubics."""
    field = nr.cubic()
    lo, hi = (0.0, 0.0, 0.0), (2.0, 1.0, 0.5)
    case = mc.build("ORDERED", mc.box((7, 9, 5), lo=lo, hi=hi))
    case.set("q", case.sample(field, "nodal"), "nodal")
    got = float(case.ds.integrate("q", zones=[0], method="simpson"))
    want = field.box_integral(lo, hi)
    assert abs(got - want) <= 1e-12 * max(1.0, abs(want))


@pytest.mark.sweep
def test_simpson_fourth_order() -> None:
    """Simpson's rule converges at fourth order for the trigonometric field."""
    errors = _box_errors("ORDERED", "nodal", (9, 17, 33), method="simpson")
    order = nr.observed_order((1 / 8, 1 / 16, 1 / 32), errors)
    assert (order >= 3.7).all(), f"errors {errors}, order {order}"
