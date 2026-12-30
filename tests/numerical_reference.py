"""Manufactured solutions and geometry computed independently of tecio.

Nothing here calls the package: the expected values of the numerical tests come from
closed forms, so a test never checks a routine against itself.

A field is a constant plus a sum of products of one-dimensional factors, each a power,
sine, cosine or exponential of one coordinate. That covers polynomials of any degree,
sinusoids with unequal wave numbers and phases, and steep exponential layers, and gives
the value, the exact gradient and the exact integral over a box in closed form.

The geometry is that of cells split into tetrahedra: volumes from determinants and
centroids from the volume-weighted centroids of the tetrahedra. For cells with planar
faces any valid split gives the same result, which makes it an independent reference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

# ======================================================================================
# One-dimensional factors
# ======================================================================================


@dataclass(frozen=True)
class Factor:
    """A function of one coordinate: ``t**n``, ``sin(k t + φ)``, ``cos(k t + φ)``
    or ``exp(k t)``.
    """

    kind: str  # "power", "sin", "cos" or "exp"
    k: float = 1.0  # power n, or wave number, or rate
    phase: float = 0.0

    def value(self, t: Array) -> Array:
        if self.kind == "power":
            return t ** int(self.k)
        if self.kind == "sin":
            return np.sin(self.k * t + self.phase)
        if self.kind == "cos":
            return np.cos(self.k * t + self.phase)
        if self.kind == "exp":
            return np.exp(self.k * t)
        raise AssertionError(self.kind)

    def derivative(self, t: Array) -> Array:
        if self.kind == "power":
            n = int(self.k)
            return n * t ** (n - 1) if n else np.zeros_like(t)
        if self.kind == "sin":
            return self.k * np.cos(self.k * t + self.phase)
        if self.kind == "cos":
            return -self.k * np.sin(self.k * t + self.phase)
        if self.kind == "exp":
            return self.k * np.exp(self.k * t)
        raise AssertionError(self.kind)

    def integral(self, a: float, b: float) -> float:
        """The exact integral from *a* to *b*."""
        if self.kind == "power":
            n = int(self.k)
            return (b ** (n + 1) - a ** (n + 1)) / (n + 1)
        if self.kind == "sin":
            return (
                np.cos(self.k * a + self.phase) - np.cos(self.k * b + self.phase)
            ) / self.k
        if self.kind == "cos":
            return (
                np.sin(self.k * b + self.phase) - np.sin(self.k * a + self.phase)
            ) / self.k
        if self.kind == "exp":
            return (np.exp(self.k * b) - np.exp(self.k * a)) / self.k
        raise AssertionError(self.kind)


ONE = Factor("power", 0)


def power(n: int) -> Factor:
    return Factor("power", n)


# ======================================================================================
# Fields
# ======================================================================================


@dataclass(frozen=True)
class Field:
    """``constant + Σ coefficient · fx(x) · fy(y) · fz(z)``.

    *degree* is the polynomial degree, or ``None`` when the field is not a polynomial.
    """

    name: str
    terms: tuple[tuple[float, Factor, Factor, Factor], ...]
    constant: float = 0.0
    degree: int | None = None
    scale: float = field(default=1.0, compare=False)  # rough size of the values

    def __call__(self, p: npt.ArrayLike) -> Array:
        p = np.asarray(p, dtype=float)
        out = np.full(p.shape[:-1], self.constant)
        for c, fx, fy, fz in self.terms:
            out = out + c * fx.value(p[..., 0]) * fy.value(p[..., 1]) * fz.value(
                p[..., 2]
            )
        return out

    def gradient(self, p: npt.ArrayLike) -> Array:
        """The exact gradient, ``(..., 3)``."""
        p = np.asarray(p, dtype=float)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        out = np.zeros(p.shape)
        for c, fx, fy, fz in self.terms:
            vx, vy, vz = fx.value(x), fy.value(y), fz.value(z)
            out[..., 0] += c * fx.derivative(x) * vy * vz
            out[..., 1] += c * vx * fy.derivative(y) * vz
            out[..., 2] += c * vx * vy * fz.derivative(z)
        return out

    def box_integral(self, lo: Sequence[float], hi: Sequence[float]) -> float:
        """The exact integral over the box ``lo ≤ p ≤ hi``."""
        volume = float(np.prod(np.subtract(hi, lo)))
        total = self.constant * volume
        for c, fx, fy, fz in self.terms:
            total += (
                c
                * fx.integral(lo[0], hi[0])
                * fy.integral(lo[1], hi[1])
                * fz.integral(lo[2], hi[2])
            )
        return float(total)

    def __add__(self, other: Field) -> Field:
        degree = (
            None
            if self.degree is None or other.degree is None
            else max(self.degree, other.degree)
        )
        return Field(
            f"{self.name}+{other.name}",
            self.terms + other.terms,
            self.constant + other.constant,
            degree,
            max(self.scale, other.scale),
        )

    def scaled(self, a: float) -> Field:
        return Field(
            f"{a}*{self.name}",
            tuple((a * c, fx, fy, fz) for c, fx, fy, fz in self.terms),
            a * self.constant,
            self.degree,
            abs(a) * self.scale,
        )


def linear(g: Sequence[float] = (1.5, -2.0, 0.75), c: float = 3.0) -> Field:
    """``g · p + c``, with unequal components so swapped axes show."""
    return Field(
        "linear",
        (
            (g[0], power(1), ONE, ONE),
            (g[1], ONE, power(1), ONE),
            (g[2], ONE, ONE, power(1)),
        ),
        c,
        1,
        sum(abs(v) for v in g) + abs(c),
    )


def quadratic() -> Field:
    """A full quadratic with every coefficient different."""
    terms = (
        (0.9, power(2), ONE, ONE),
        (-0.5, ONE, power(2), ONE),
        (0.3, ONE, ONE, power(2)),
        (0.7, power(1), power(1), ONE),
        (-0.2, ONE, power(1), power(1)),
        (0.4, power(1), ONE, power(1)),
    )
    return linear() + Field("quadratic", terms, 0.0, 2, 3.0)


def cubic() -> Field:
    """A cubic with a mixed term, beyond what any method here reproduces exactly."""
    terms = (
        (0.25, power(3), ONE, ONE),
        (-0.15, ONE, power(2), power(1)),
        (0.35, power(1), power(1), power(1)),
        (0.1, ONE, ONE, power(3)),
    )
    return quadratic() + Field("cubic", terms, 0.0, 3, 1.0)


def trig(
    k: Sequence[float] = (1.3, 0.7, 2.1), phase: Sequence[float] = (0.4, -0.2, 0.5)
) -> Field:
    """``sin(k₁x+φ₁)·cos(k₂y+φ₂)·sin(k₃z+φ₃) + 0.5``, infinitely differentiable.

    The wave numbers are unequal and not multiples of each other, and the phases put
    no zero of a derivative on a grid line, so no two components of the gradient are
    equal and a wrong stencil weight on any axis shows.
    """
    return Field(
        "trig",
        (
            (
                1.0,
                Factor("sin", k[0], phase[0]),
                Factor("cos", k[1], phase[1]),
                Factor("sin", k[2], phase[2]),
            ),
        ),
        0.5,
        None,
        1.5,
    )


def boundary_layer(delta: float) -> Field:
    """``1 − exp(−z/δ)·cos(πx)·sin(πy)``: a layer of thickness δ at the wall z = 0.

    At the wall ``∂f/∂z = cos(πx)·sin(πy)/δ``; the field varies on the scale δ normal
    to the wall and on the scale 1 along it.
    """
    return Field(
        f"layer({delta:g})",
        (
            (
                -1.0,
                Factor("cos", np.pi, 0.0),
                Factor("sin", np.pi, 0.0),
                Factor("exp", -1.0 / delta),
            ),
        ),
        1.0,
        None,
        2.0,
    )


def bump(
    p: npt.ArrayLike, centre: Sequence[float], radius: float, height: float = 1.0
) -> Array:
    """A smooth bump, ``h·exp(1 − 1/(1 − (r/R)²))`` inside radius R and 0 outside.

    Infinitely differentiable, and zero with all its derivatives outside the ball,
    so a field plus a bump is unchanged near a boundary the ball does not reach.
    """
    r2 = np.sum((np.asarray(p, dtype=float) - np.asarray(centre)) ** 2, axis=-1)
    s = r2 / radius**2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = height * np.exp(1.0 - 1.0 / (1.0 - s))
    return np.where(s < 1.0, out, 0.0)


# ======================================================================================
# Geometry, by tetrahedra
# ======================================================================================

#: Six tetrahedra of a Tecplot brick (corners 0-3 below, 4-7 above) about its diagonal
#: 0-6. On a brick with planar faces they fill it exactly.
HEX_TETS = (
    (0, 1, 2, 6),
    (0, 2, 3, 6),
    (0, 3, 7, 6),
    (0, 7, 4, 6),
    (0, 4, 5, 6),
    (0, 5, 1, 6),
)

#: Three tetrahedra of a prism, triangle 0-1-2 below and 3-4-5 above.
PRISM_TETS = ((0, 1, 2, 5), (0, 1, 5, 4), (0, 4, 5, 3))


def tet_volumes(corners: Array) -> Array:
    """Unsigned volumes of tetrahedra, corners ``(..., 4, 3)``."""
    a = corners[..., 1, :] - corners[..., 0, :]
    b = corners[..., 2, :] - corners[..., 0, :]
    c = corners[..., 3, :] - corners[..., 0, :]
    return np.abs(np.einsum("...i,...i->...", a, np.cross(b, c))) / 6.0


def split_cells(node_map: npt.ArrayLike, pattern: Sequence[Sequence[int]]) -> Array:
    """Return the tetrahedra of each cell, ``(cells, len(pattern), 4)`` node indices."""
    node_map = np.asarray(node_map)
    return np.stack([node_map[:, list(t)] for t in pattern], axis=1)


def cell_geometry(points: Array, tets: Array) -> tuple[Array, Array]:
    """Volumes and centroids of cells given as tetrahedra, ``(cells, m, 4)``.

    The centroid is the volume-weighted mean of the tetrahedra's centroids, the first
    moment divided by the volume, not the mean of the corners.

    Returns:
        ``(volumes, centroids)``.
    """
    corners = points[tets]  # (cells, m, 4, 3)
    volumes = tet_volumes(corners)  # (cells, m)
    centers = corners.mean(axis=2)  # (cells, m, 3)
    total = volumes.sum(axis=1)
    centroids = np.einsum("cm,cmi->ci", volumes, centers) / total[:, None]
    return total, centroids


#: Faces of each cell shape, counterclockwise seen from outside.
CELL_FACES = {
    "TETRAHEDRON": ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    "PRISM": ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    "HEXAHEDRON": (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ),
}


def mean_split_geometry(
    points: Array, shape: str, node_map: npt.ArrayLike
) -> tuple[Array, Array]:
    """Volumes and centroids of cells split about the means of their corners.

    Each face is split into triangles about the mean of its corners, and each
    triangle joined to the mean of the cell's corners: the definition tecio
    documents for :meth:`Zone.cell_measures <tecio.Zone.cell_measures>`. It holds
    for warped faces too; on planar faces it agrees with any other split.

    Returns:
        ``(volumes, centroids)``, one row per cell.
    """
    node_map = np.asarray(node_map)
    corners = points[node_map]  # (cells, k, 3)
    centre = corners.mean(axis=1)
    volume = np.zeros(len(node_map))
    moment = np.zeros((len(node_map), 3))
    for face in CELL_FACES[shape]:
        loop = corners[:, list(face)]
        middle = loop.mean(axis=1)
        for i in range(len(face)):
            a, b = loop[:, i], loop[:, (i + 1) % len(face)]
            # Outward faces counterclockwise make (a - c, b - c, m - c) positive
            v = (
                np.einsum("ij,ij->i", a - centre, np.cross(b - centre, middle - centre))
                / 6
            )
            volume += v
            moment += v[:, None] * (centre + a + b + middle) / 4
    return volume, moment / volume[:, None]


def rotation(axis: Sequence[float], angle: float) -> Array:
    """The rotation matrix about *axis* by *angle* (radians), Rodrigues' formula."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


# ======================================================================================
# Error measures and observed order
# ======================================================================================


def max_error(got: npt.ArrayLike, want: npt.ArrayLike) -> tuple[float, int]:
    """Largest absolute error over all components and its flat row index.

    The shapes must match and every value must be finite: a NaN is never skipped,
    since one invalid component would otherwise hide its whole point.

    Raises:
        AssertionError: If the shapes differ or a value is not finite.
    """
    got_arr = np.asarray(got, dtype=float)
    want_arr = np.asarray(want, dtype=float)
    assert got_arr.shape == want_arr.shape, f"shape {got_arr.shape} != {want_arr.shape}"
    bad = ~np.isfinite(got_arr)
    assert not bad.any(), f"{int(bad.sum())} non-finite values"
    assert np.isfinite(want_arr).all(), "non-finite reference"
    diff = np.abs(got_arr - want_arr)
    diff = diff.reshape(len(diff), -1).max(axis=1) if diff.ndim > 1 else diff
    row = int(np.argmax(diff))
    return float(diff[row]), row


def observed_order(spacings: Sequence[float], errors: Sequence[float]) -> Array:
    """Orders between successive refinements, ``log(e₁/e₂)/log(h₁/h₂)``."""
    h = np.asarray(spacings, dtype=float)
    e = np.asarray(errors, dtype=float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
