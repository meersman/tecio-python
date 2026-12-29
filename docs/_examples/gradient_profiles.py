"""Compare gradient methods along a wall-normal profile, as in the user guide.

A structured block of nodes ``p[i, j, k]``, ``i`` away from the wall, is written
three ways, as an ORDERED zone, as bricks and as tetrahedra, and each method's
gradient of a scalar is dotted with the wall normal at one station. Run it
without arguments for the synthetic case of the guide, a curved wall with
grid lines that lean, or as ``gradient_profiles.py block.npz TITLE STEM`` for a
block saved with ``numpy.savez("block.npz", p=p, q=q)``, ``p`` the nodes
``(ni, nj, nk, 3)`` with ``i`` away from the wall and ``k`` along it in the
plane drawn, and ``q`` the values. The station is the middle of the block.
"""

import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np

import tecio

# Six tetrahedra about the diagonal of each brick, from its first to its last
# corner, so every face is split by the diagonal through its first corner
KUHN = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6))
KUHN += ((0, 5, 1, 6),)


def bricks(shape: tuple[int, int, int]) -> np.ndarray:
    """Return the node map of the bricks of a block of nodes of *shape*."""
    ni, nj, nk = shape
    c = np.arange(ni * nj * nk).reshape(shape)[:-1, :-1, :-1].ravel()
    di, dj = nj * nk, nk
    return np.column_stack([
        c,
        c + di,
        c + di + dj,
        c + dj,
        c + 1,
        c + di + 1,
        c + di + dj + 1,
        c + dj + 1,
    ])


def zone_of(
    p: np.ndarray, q: np.ndarray, kind: str
) -> tuple[tecio.Dataset, tecio.Zone]:
    """Return a dataset of one zone of *kind* (ORDERED, FEBRICK or FETETRAHEDRON)."""
    ds = tecio.Dataset()
    if kind == "ORDERED":
        data = {"x": p[..., 0], "y": p[..., 1], "z": p[..., 2], "q": q}
        zone = ds.create_ordered_zone(data=data)
    else:
        hexes = bricks(q.shape)
        cells = (
            hexes
            if kind == "FEBRICK"
            else np.concatenate([hexes[:, list(t)] for t in KUHN])
        )
        flat = p.reshape(-1, 3)
        data = {"x": flat[:, 0], "y": flat[:, 1], "z": flat[:, 2], "q": q.ravel()}
        zone = ds.create_fe_zone(zone_type=kind, node_map=cells, data=data)
    ds.set_grid(x="x", y="y", z="z")
    return ds, zone


def normal_derivative(zone: tecio.Zone, values, method: str, n) -> np.ndarray:
    """Return the gradient of *values* by *method*, dotted with *n*."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grad = zone.gradient(values, method=method)
    return np.asarray(grad.dot(n)).ravel()


def profiles(p, q, station, n, kind):
    """Return each method's normal derivative as (points, values).

    Nodal methods are on the station's grid line, cell-centered ones in the
    cells beside it.
    """
    ni, nj, nk = q.shape
    j, k = station
    line = np.ravel_multi_index((np.arange(ni), j, k), q.shape)
    out = {}
    if kind == "ORDERED":
        _ds, zone = zone_of(p, q, kind)
        out["differences"] = (
            p[:, j, k],
            normal_derivative(zone, "q", "differences", n)[line],
        )
        return out
    _ds, zone = zone_of(p, q, kind)
    for method in ("element", "least-squares"):
        out[method] = (p[:, j, k], normal_derivative(zone, "q", method, n)[line])
    # Cell values as the mean of their corners, the cells of the brick column
    # whose first corner is the station
    cells = np.asarray(zone.node_map)
    flat = p.reshape(-1, 3)
    centre = flat[cells].mean(axis=1)
    mean = q.ravel()[cells].mean(axis=1)
    column = np.ravel_multi_index((np.arange(ni - 1), j, k), (ni - 1, nj - 1, nk - 1))
    per = 1 if kind == "FEBRICK" else len(KUHN)
    beside = (
        np.arange(per)[:, None] * ((ni - 1) * (nj - 1) * (nk - 1)) + column
    ).ravel()
    for method in ("least-squares", "green-gauss", "green-gauss-corrected"):
        d = normal_derivative(zone, mean, method, n)
        out[f"cell {method}"] = (centre[beside], d[beside])
    return out


STYLE = {
    "exact": {"color": "black", "lw": 2.5, "label": "exact"},
    "differences": {"color": "black", "lw": 2.5, "label": "structured differences"},
    "structured": {
        "color": "0.4",
        "lw": 1.5,
        "ls": ":",
        "label": "structured differences",
    },
    "element": {"color": "tab:blue", "lw": 1.5, "label": "element (nodal)"},
    "least-squares": {
        "color": "tab:orange",
        "lw": 1.5,
        "ls": "--",
        "label": "least squares (nodal)",
    },
    "cell least-squares": {
        "color": "tab:orange",
        "marker": "s",
        "label": "least squares (cell)",
    },
    "cell green-gauss": {
        "color": "tab:green",
        "marker": "o",
        "label": "Green-Gauss (cell)",
    },
    "cell green-gauss-corrected": {
        "color": "tab:red",
        "marker": "^",
        "label": "Green-Gauss corrected (cell)",
    },
}


def figure(p, q, station, n, wall, curves, reference, kind, title, path, window):
    """Draw the three panels of one comparison.

    They are (a) the mesh around the station with the profile's ray, (b) the
    profile of *q* and (c) the normal derivative of each method.
    """
    j, k = station
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    # (a) the plane of the station: along the wall and along the normal
    t = p[0, j, k + 1] - p[0, j, k - 1]
    t -= (t @ n) * n
    t /= np.linalg.norm(t)
    plane = p[:, j, :]
    u = (plane - wall) @ t
    v = (plane - wall) @ n
    a = ax[0]
    for i in range(plane.shape[0]):
        a.plot(u[i], v[i], color="0.55", lw=0.4)
    for kk in range(plane.shape[1]):
        a.plot(u[:, kk], v[:, kk], color="0.55", lw=0.4)
    if kind == "FETETRAHEDRON":
        for i in range(plane.shape[0] - 1):
            for kk in range(plane.shape[1] - 1):
                a.plot(
                    [u[i, kk], u[i + 1, kk + 1]],
                    [v[i, kk], v[i + 1, kk + 1]],
                    color="0.75",
                    lw=0.3,
                )
    a.plot([0, 0], [0, window], color="crimson", lw=2, label="profile")
    a.set_xlim(-0.6 * window, 0.6 * window)
    a.set_ylim(-0.1 * window, window)
    a.set_aspect("equal")
    a.set_xlabel("along the wall")
    a.set_ylabel("along the wall normal")
    a.set_title(f"(a) {kind} cells at the station")
    a.legend(loc="upper right")
    # (b) the profile
    y = (p[:, j, k] - wall) @ n
    ax[1].semilogy(q[:, j, k], np.maximum(y, y[1] / 2), color="black", marker=".", ms=3)
    ax[1].set_xlabel("q")
    ax[1].set_ylabel("wall distance")
    ax[1].set_title("(b) the values differentiated")
    # (c) the normal derivatives
    c = ax[2]
    ry, rv = reference
    c.semilogy(
        rv,
        np.maximum(ry, y[1] / 2),
        **STYLE["exact" if title.startswith("Synthetic") else "differences"],
    )
    for name, (points, values) in curves.items():
        d = (points - wall) @ n
        keep = d > 0
        style = dict(STYLE[name])
        if "marker" in style:
            c.semilogy(values[keep], d[keep], ls="none", ms=4, mfc="none", **style)
        else:
            c.semilogy(values[keep], d[keep], **style)
    c.set_xlabel("∂q/∂n")
    c.set_ylabel("wall distance")
    c.set_title("(c) the wall-normal derivative")
    c.legend(fontsize=8)
    for axis in ax[1:]:
        axis.set_ylim(y[1] / 2, y[-1])
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def synthetic():
    """Return the nodes, the values and their exact gradient of the synthetic case.

    A wall curved to a radius of 0.05 has grid lines that lean away from its
    normal, and the boundary-layer profile also varies along the wall.

    Returns:
        The nodes, the values and the exact gradient.
    """
    radius, delta = 0.05, 0.004
    t = np.linspace(-0.6, 0.6, 25)
    y = np.r_[0, np.cumsum(1e-5 * 1.2 ** np.arange(36))]
    z = np.linspace(0, 0.01, 5)
    # i away from the wall, j along z, k around the wall
    yy, zz, tt = np.meshgrid(y, z, t, indexing="ij")
    r = radius + yy
    theta = tt + 12 * yy  # grid lines lean, by a cell every 4 thousandths
    p = np.stack([r * np.cos(theta), r * np.sin(theta), zz], -1)
    # q = g(D) (1 + 0.3 cos 4θ), D = r - radius, level along the wall at the
    # station so the cells either side of the profile see the same profile
    g = np.tanh(yy / delta)
    wave = 1 + 0.3 * np.cos(4 * theta)
    q = g * wave
    radial = (1 - g**2) / delta * wave
    tangential = -g * 0.3 * 4 * np.sin(4 * theta) / r
    er = np.stack([np.cos(theta), np.sin(theta), 0 * r], -1)
    et = np.stack([-np.sin(theta), np.cos(theta), 0 * r], -1)
    grad = radial[..., None] * er + tangential[..., None] * et
    return p, q, grad


def main() -> None:
    """Draw the figures of the synthetic case, or of a block given."""
    if len(sys.argv) > 1:
        block = np.load(sys.argv[1])
        p, q, grad = block["p"], block["q"], None
        title = sys.argv[2] if len(sys.argv) > 2 else "Profile"
        stem = sys.argv[3] if len(sys.argv) > 3 else "profile"
    else:
        p, q, grad = synthetic()
        title, stem = (
            "Synthetic: curved wall, leaning grid lines",
            "gradients-synthetic",
        )
    station = (q.shape[1] // 2, q.shape[2] // 2)
    j, k = station
    wall = p[0, j, k]
    n = np.cross(p[0, j + 1, k] - p[0, j - 1, k], p[0, j, k + 1] - p[0, j, k - 1])
    n /= np.linalg.norm(n)
    if n @ (p[1, j, k] - wall) < 0:
        n = -n
    y = (p[:, j, k] - wall) @ n
    structured = profiles(p, q, station, n, "ORDERED")["differences"]
    reference = (y, grad[:, j, k] @ n if grad is not None else structured[1])
    window = 4 * np.linalg.norm(p[0, j, k + 1] - p[0, j, k])
    for kind in ("FEBRICK", "FETETRAHEDRON"):
        curves = profiles(p, q, station, n, kind)
        if grad is not None:
            # with an exact reference, the structured differences are one more method
            curves = {"structured": structured, **curves}
        figure(
            p,
            q,
            station,
            n,
            wall,
            curves,
            reference,
            kind,
            f"{title}: {kind}",
            f"{stem}-{kind.lower()}.png",
            window,
        )


if __name__ == "__main__":
    main()
