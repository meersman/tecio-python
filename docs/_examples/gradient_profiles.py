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


class Camera:
    """A perspective view of points in space, looking at *target* from *towards*."""

    def __init__(self, target, towards, distance, up=(0.0, 0.0, 1.0)) -> None:
        """Place the eye *distance* from *target* along *towards*, *up* upward."""
        towards = np.asarray(towards, float)
        towards /= np.linalg.norm(towards)
        self.eye = np.asarray(target) + distance * towards
        self.forward = -towards
        right = np.cross(self.forward, up)
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)

    def depth(self, points: np.ndarray) -> np.ndarray:
        """Return the distance of *points* in front of the eye."""
        return (points - self.eye) @ self.forward

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Return the points as seen, ``(..., 2)``."""
        v = points - self.eye
        depth = v @ self.forward
        return np.stack([v @ self.right / depth, v @ self.up / depth], -1)


def quads(grid: np.ndarray) -> np.ndarray:
    """Return the quadrilaterals of a structured grid of points, ``(n, 4, 3)``."""
    return np.stack(
        [grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], -2
    ).reshape(-1, 4, 3)


def draw_scene(ax, camera, surface, sheet, ray, kind) -> None:
    """Draw the shaded *surface*, the grid *sheet* and the *ray* on *ax*.

    Faces and grid lines are drawn together from the farthest to the nearest,
    so the body hides the grid behind it and the grid shows in front of it.
    """
    from matplotlib.collections import PolyCollection

    cells = quads(surface)
    normal = np.cross(cells[:, 2] - cells[:, 0], cells[:, 3] - cells[:, 1])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-300
    light = np.abs(normal @ (camera.up + 0.5 * camera.right - camera.forward))
    shade = 0.3 + 0.55 * light / light.max()
    segments = [np.stack([sheet[:-1], sheet[1:]], -2).reshape(-1, 2, 3)]
    segments += [np.stack([sheet[:, :-1], sheet[:, 1:]], -2).reshape(-1, 2, 3)]
    if kind == "FETETRAHEDRON":
        # the diagonal of each face through its first corner
        segments += [np.stack([sheet[:-1, :-1], sheet[1:, 1:]], -2).reshape(-1, 2, 3)]
    segments = np.concatenate(segments)
    items = [camera(c) for c in cells] + [camera(seg) for seg in segments]
    depth = np.r_[camera.depth(cells.mean(axis=1)), camera.depth(segments.mean(axis=1))]
    faces = [(g, g, g, 1.0) for g in shade] + [(0, 0, 0, 0)] * len(segments)
    edges = [(0, 0, 0, 0)] * len(cells) + [(0.16, 0.24, 0.96, 1.0)] * len(segments)
    widths = [0.0] * len(cells) + [0.35] * len(segments)
    order = np.argsort(-depth)
    ax.add_collection(
        PolyCollection(
            [items[i] for i in order],
            closed=False,
            facecolors=[faces[i] for i in order],
            edgecolors=[edges[i] for i in order],
            linewidths=[widths[i] for i in order],
        )
    )
    ax.plot(*camera(ray).T, color="crimson", lw=2, zorder=3)


def draw_close(ax, camera, sheet, ray, kind) -> None:
    """Draw the grid *sheet* close to the wall, the body below it in grey.

    Close to the wall the faces of the body are larger than the view, so the
    body is drawn as the band below the wall in the plane of the grid.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    wall = sheet[0]
    inward = sheet[0] - sheet[1]
    inward /= np.linalg.norm(inward, axis=-1, keepdims=True)
    depth = 0.25 * np.linalg.norm(np.ptp(wall, axis=0))
    band = np.concatenate([wall, (wall + depth * inward)[::-1]])
    ax.add_patch(Polygon(camera(band), facecolor="0.7", edgecolor="none"))
    lines = [sheet[i] for i in range(sheet.shape[0])]
    lines += [sheet[:, k] for k in range(sheet.shape[1])]
    if kind == "FETETRAHEDRON":
        lines += list(np.stack([sheet[:-1, :-1], sheet[1:, 1:]], -2).reshape(-1, 2, 3))
    ax.add_collection(
        LineCollection(
            [camera(line) for line in lines], colors="#2a3cf5", linewidths=0.35
        )
    )
    ax.plot(*camera(ray).T, color="crimson", lw=2)


def figure(case, curves, reference, kind, path) -> None:
    """Draw the three panels of one comparison, each titled below it.

    They are (a) the body, the grid at the station and the profile, with a
    window close to the wall, (b) the profile of the values and (c) the
    estimated wall-normal derivative of each method.
    """
    p, q, n, wall = case["p"], case["q"], case["n"], case["wall"]
    j, k = case["station"]
    eta = (p[:, j, k] - wall) @ n
    fig = plt.figure(figsize=(17, 5.6))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.5, 1, 1), left=0.01, right=0.99, bottom=0.2, wspace=0.28
    )
    ax = [fig.add_subplot(grid[i]) for i in range(3)]
    below = {"ha": "center", "va": "top", "fontsize": 12}

    # (a) the scene and a window at the wall
    a = ax[0]
    camera = case["camera"]
    ray = wall + np.outer([0.0, case["ray"]], n)
    draw_scene(a, camera, case["surface"], case["sheet"], ray, kind)
    seen = camera(quads(case["surface"]).reshape(-1, 3))
    lo, hi = seen.min(axis=0), seen.max(axis=0)
    pad = 0.08 * (hi - lo)
    a.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    a.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    a.set_aspect("equal")
    a.axis("off")
    # the window in the corner away from the station
    at = (camera(wall) - (lo - pad)) / (hi - lo + 2 * pad)
    left = 0.0 if at[0] > 0.5 else 0.52
    bottom = 0.5 if at[1] < 0.5 else 0.0
    window = a.inset_axes([left, bottom, 0.48, 0.5])
    draw_close(window, camera, case["sheet"], ray, kind)
    centre = camera(wall + 0.4 * case["zoom"] * n)
    half = camera(wall + case["zoom"] * case["along"]) - camera(wall)
    half = 0.5 * np.hypot(*half)
    window.set_xlim(centre[0] - half, centre[0] + half)
    window.set_ylim(centre[1] - half, centre[1] + half)
    window.set_aspect("equal")
    window.set_xticks([])
    window.set_yticks([])
    a.indicate_inset_zoom(window, edgecolor="black")
    a.text(
        0.5,
        -0.04,
        f"(a) {kind} cells at station {case['label']}",
        transform=a.transAxes,
        **below,
    )

    # (b) the profile
    floor = eta[1] / 2
    b = ax[1]
    b.semilogy(q[:, j, k], np.maximum(eta, floor), color="black", marker=".", ms=3)
    b.set_xlabel(case["symbol"])
    b.text(0.5, -0.14, f"(b) {case['name']} profile", transform=b.transAxes, **below)

    # (c) the estimated wall-normal derivatives
    c = ax[2]
    ry, rv = reference
    c.semilogy(rv, np.maximum(ry, floor), **STYLE[case["reference"]])
    for name, (points, values) in curves.items():
        d = (points - wall) @ n
        keep = d > 0
        style = dict(STYLE[name])
        if "marker" in style:
            c.semilogy(values[keep], d[keep], ls="none", ms=4, mfc="none", **style)
        else:
            c.semilogy(values[keep], d[keep], **style)
    c.set_xlabel(f"∂{case['symbol']}/∂n")
    c.legend(fontsize=8, loc="upper right")
    c.text(
        0.5,
        -0.14,
        "(c) Estimated wall-normal gradients",
        transform=c.transAxes,
        **below,
    )
    for axis in (b, c):
        axis.set_ylabel("wall-normal coordinate, η")
        axis.set_ylim(floor, eta[-1])
        axis.grid(True, which="major", color="0.85")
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


def station_of(p: np.ndarray) -> dict:
    """Return the station in the middle of the block, its wall node and normal."""
    j, k = p.shape[1] // 2, p.shape[2] // 2
    wall = p[0, j, k]
    along = p[0, j, k + 1] - p[0, j, k - 1]
    across = p[0, j + 1, k] - p[0, j - 1, k]
    n = np.cross(across, along)
    n /= np.linalg.norm(n)
    if n @ (p[1, j, k] - wall) < 0:
        n = -n
    return {
        "station": (j, k),
        "wall": wall,
        "n": n,
        "along": along / np.linalg.norm(along),
        "across": across / np.linalg.norm(across),
    }


def main() -> None:
    """Draw the figures of the synthetic case, or of a block given."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", nargs="?", help="a block saved with numpy.savez")
    parser.add_argument("--name", default="φ", help="what the values are")
    parser.add_argument("--symbol", default="φ", help="their symbol")
    parser.add_argument("--label", default="", help="the station, as x = 0.3")
    parser.add_argument("--stem", default="profile", help="start of the file names")
    args = parser.parse_args()
    if args.block:
        block = np.load(args.block)
        p, q, grad = block["p"], block["q"], None
        case = {"p": p, "q": q, **station_of(p)}
        # optional, the whole body and grid at the station, and the view
        case["surface"] = block["surface"] if "surface" in block else p[0]
        j = case["station"][0]
        case["sheet"] = block["sheet"] if "sheet" in block else p[:, j, :]
        case.update(
            name=args.name, symbol=args.symbol, label=args.label, stem=args.stem
        )
        towards = block["towards"] if "towards" in block else case["n"] + case["across"]
        up = block["up"] if "up" in block else case["n"]
        distance = float(block["distance"]) if "distance" in block else 1.0
        case["zoom"] = float(block["zoom"]) if "zoom" in block else 1e-3
        case["ray"] = float(block["ray"]) if "ray" in block else 5e-3
    else:
        p, q, grad = synthetic()
        case = {"p": p, "q": q, **station_of(p)}
        j = case["station"][0]
        # a body around the wall, a cylinder with a round nose, and the whole
        # ring of grid at the station, its grid lines leaning as the block's
        j, k = case["station"]
        z_station = p[0, j, 0, 2]
        zz = np.r_[np.linspace(-0.2, -0.15, 12), np.linspace(-0.15, 0.08, 24)[1:]]
        rr = np.sqrt(np.clip(0.05**2 - np.minimum(zz + 0.15, 0) ** 2, 0, None))
        zs, theta = np.meshgrid(zz, np.linspace(0, 2 * np.pi, 121), indexing="ij")
        radius = np.interp(zs, zz, rr)
        body = np.stack([radius * np.cos(theta), radius * np.sin(theta), zs], -1)
        layers = np.hypot(p[:, j, k, 0], p[:, j, k, 1]) - 0.05
        yy, tt = np.meshgrid(
            np.r_[layers, layers[-1] * 1.2 ** np.arange(1, 7)],
            0.05 * np.arange(-62, 63),  # the block's spacing around the wall
            indexing="ij",
        )
        lean = tt + 12 * np.minimum(yy, layers[-1])
        ring = np.stack(
            [
                (0.05 + yy) * np.cos(lean),
                (0.05 + yy) * np.sin(lean),
                0 * yy + z_station,
            ],
            -1,
        )
        case.update(
            surface=body,
            sheet=ring,
            name="φ",
            symbol="φ",
            label=f"z = {z_station:g}",
            stem="gradients-synthetic",
            zoom=1.2e-3,
            ray=0.012,
        )
        # from ahead of the station, beside the nose, as for the ogive
        towards = np.array([0.45, 0.3, -1.0])
        up = np.array([0.0, 1.0, 0.0])
        distance = 0.75
    case["camera"] = Camera(case["wall"], towards, distance, up=up)
    j, k = case["station"]
    n, wall = case["n"], case["wall"]
    y = (p[:, j, k] - wall) @ n
    structured = profiles(p, q, case["station"], n, "ORDERED")["differences"]
    if grad is not None:
        reference = (y, grad[:, j, k] @ n)
        case["reference"] = "exact"
    else:
        reference = (y, structured[1])
        case["reference"] = "differences"
    for kind in ("FEBRICK", "FETETRAHEDRON"):
        curves = profiles(p, q, case["station"], n, kind)
        if grad is not None:
            # with an exact reference, the structured differences are one more method
            curves = {"structured": structured, **curves}
        figure(case, curves, reference, kind, f"{case['stem']}-{kind.lower()}.png")


if __name__ == "__main__":
    main()
