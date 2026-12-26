#!/usr/bin/env python3
"""pytest tests for many lines at once: ``Dataset.slice_lines``.

A line steps from cell to cell, so it is right when it gives the points and values
:meth:`Dataset.slice_line` gives for the same line. The tests double as a reference:

* Random lines through every kind of cell: ordered, FE, FEMIXED, polygons and
  polyhedra, faces of four nodes that are not planar, and concave cells.
* Lines through nodes and along edges and faces, as along a grid line.
* Lines into other zones, and out and back in around a concave wall.
* Lines from a curved wall of high aspect ratio cells in single precision.
* Batches, ``extend``, ``to_dataset``, start cells, and errors.
* The cells of a grid are made once, and go with their dataset.

Run directly:

    $ python tests/test_dataset_lines.py -v
"""

from __future__ import annotations

import gc
import sys
import tracemalloc
import weakref
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import test_dataset_probe as probes
from create_test_data import (
    create_femixed_block,
    create_femixed_volume,
    create_poly_bconn_fine,
    create_polyhedron_cube_pair,
    create_polyhedron_mixed_faces,
)

from tecio import Dataset, LineBatch, ZoneType
from tecio._probe import _SIMPLICES

_linear = probes._linear


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run in an empty directory, away from an alias file of the machine."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)


# ======================================================================================
# Meshes
# ======================================================================================


def _wavy(*coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a field that is not linear, so values come from the right nodes."""
    x, y = coords[0], coords[1]
    out = np.sin(1.3 * x) + y * y + 0.5 * x * y
    if len(coords) > 2:
        out = out + 0.5 * x * coords[2] - coords[2]
    return out


def _warped(dimension: int, seed: int = 0) -> list[npt.NDArray[np.float64]]:
    """Return the nodes of a unit square or cube, 7 x 6 x 5, inner nodes moved.

    Faces of four nodes are not planar.
    """
    counts = (7, 6, 5)[:dimension]
    rng = np.random.default_rng(seed)
    nodes = list(np.meshgrid(*[np.linspace(0, 1, n) for n in counts], indexing="ij"))
    inner = np.ones(nodes[0].shape, dtype=bool)
    for axis in range(dimension):
        edge = [slice(None)] * dimension
        for end in (0, -1):
            edge[axis] = end
            inner[tuple(edge)] = False
    for axis, n in enumerate(counts):
        nodes[axis] = nodes[axis] + inner * rng.uniform(-0.25, 0.25, inner.shape) / (
            n - 1
        )
    return nodes


def _mesh(kind: str, dimension: int) -> Dataset:
    """Return the warped grid as one zone of *kind*, with ``f`` and ``c``.

    *kind* is ``ordered``, ``fe`` (quadrilaterals or bricks), ``simplex``
    (triangles or tetrahedra), ``mixed`` (hexahedra and prisms) or ``poly``.
    """
    nodes = _warped(dimension)
    names = ("x", "y", "z")[:dimension]
    ds = Dataset()
    cells = tuple(n - 1 for n in nodes[0].shape)
    zone = ds.create_ordered_zone(
        data={
            **dict(zip(names, nodes, strict=True)),
            "f": _wavy(*nodes),
            "c": np.arange(np.prod(cells), dtype=np.float64).reshape(cells, order="F"),
        },
        locations={"c": "cell"},
    )
    ds.set_grid(*names)
    if kind == "ordered":
        return ds
    fe = zone.to_fe()
    data = {name: np.asarray(fe[name]) for name in (*names, "f", "c")}
    maps = np.asarray(fe.node_map)
    out = Dataset()
    if kind == "fe":
        out.create_fe_zone(
            zone_type=fe.zone_type, data=data, node_map=maps, locations={"c": "cell"}
        )
    elif kind == "simplex":
        split = _SIMPLICES[maps.shape[1]]
        data["c"] = np.repeat(data["c"], len(split))
        out.create_fe_zone(
            zone_type=ZoneType.FETRIANGLE if dimension == 2 else ZoneType.FETETRAHEDRON,
            data=data,
            node_map=maps[:, split].reshape(-1, split.shape[1]),
            locations={"c": "cell"},
        )
    elif kind == "mixed":
        # Prisms in whole columns of cells, so faces between cells match
        column = np.arange(len(maps)) % cells[0] < cells[0] // 2
        prisms = maps[column][:, [[0, 1, 2, 4, 5, 6], [0, 2, 3, 4, 6, 7]]]
        data["c"] = np.r_[data["c"][~column], np.repeat(data["c"][column], 2)]
        out.create_femixed_zone(
            data=data,
            cell_shapes=["HEXAHEDRON", "PRISM"],
            node_maps=[maps[~column], prisms.reshape(-1, 6)],
            locations={"c": "cell"},
        )
    elif kind == "poly":
        _add_poly(out, data, maps, dimension)
    out.set_grid(*names)
    return out


def _add_poly(
    ds: Dataset, data: dict, maps: npt.NDArray[np.int64], dimension: int
) -> None:
    """Add quadrilaterals or bricks *maps* as one polygon or polyhedron zone."""
    xyz = np.column_stack([data[n] for n in ("x", "y", "z")[:dimension]])
    if dimension == 2:
        local = [(0, 1), (1, 2), (2, 3), (3, 0)]
    else:
        local = [
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ]
    rings = maps[:, local].reshape(-1, len(local[0]))
    owner = np.repeat(np.arange(len(maps)), len(local))
    _, first, which = np.unique(
        np.sort(rings, axis=1), axis=0, return_index=True, return_inverse=True
    )
    which = which.ravel()
    faces = rings[first]
    points = xyz[faces]
    if dimension == 2:
        step = points[:, 1] - points[:, 0]
        normal = np.column_stack([step[:, 1], -step[:, 0]])
    else:
        normal = np.cross(points[:, 2] - points[:, 0], points[:, 3] - points[:, 1])
    # A face's normal points away from its left cell
    out = np.einsum(
        "kd,kd->k",
        normal[which],
        points[which].mean(axis=1) - xyz[maps].mean(axis=1)[owner],
    )
    left = np.full(len(faces), -1)
    right = np.full(len(faces), -1)
    left[which[out > 0]] = owner[out > 0]
    right[which[out <= 0]] = owner[out <= 0]
    flip = left < 0
    faces[flip] = faces[flip][:, ::-1]
    left[flip], right[flip] = right[flip], -1
    ds.create_poly_zone(
        zone_type=ZoneType.FEPOLYGON if dimension == 2 else ZoneType.FEPOLYHEDRON,
        data=data,
        locations={"c": "cell"},
        face_nodes=faces.ravel(),
        face_node_counts=None if dimension == 2 else np.full(len(faces), 4),
        face_left_elements=left,
        face_right_elements=right,
    )


def _random_lines(
    count: int, low: npt.ArrayLike, high: npt.ArrayLike, seed: int = 1
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return *count* random starts and ends in the box *low* to *high*."""
    rng = np.random.default_rng(seed)
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    return rng.uniform(low, high, (count, len(low))), rng.uniform(
        low, high, (count, len(low))
    )


def _batch(ds: Dataset, starts, ends, **kwargs) -> LineBatch:
    """Return the one batch of lines *starts* to *ends*."""
    batches = list(ds.slice_lines(starts, ends, **kwargs))
    assert len(batches) == 1
    return batches[0]


# ======================================================================================
# The same as slice_line
# ======================================================================================


def _reference(
    ds: Dataset, start, end, names: tuple[str, ...]
) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray[np.float64]]] | None:
    """Return the points and values of ``slice_line``, pieces of no length dropped.

    Returns:
        ``None`` when ``slice_line`` does not start at *start*: no cell holds it.
    """
    pieces = ds.slice_line(start, end).zones
    if not len(pieces):
        return None
    grid = tuple(ds.grid)
    points = np.concatenate([
        np.column_stack([np.asarray(z[k], dtype=float).ravel() for k in grid])
        for z in pieces
    ])
    distance = (points - start) @ (
        np.subtract(end, start) / np.linalg.norm(np.subtract(end, start))
    )
    order = np.argsort(distance, kind="stable")
    keep = np.r_[True, np.diff(distance[order]) > 1e-12]
    points = points[order][keep]
    if np.linalg.norm(points[0] - start) > 1e-12:
        return None
    values = {}
    for name in names:
        values[name] = np.concatenate([
            np.asarray(z[name], dtype=float).ravel() for z in pieces
        ])[order][keep]
    return points, values


def _check_lines(
    ds: Dataset, starts, ends, field: Callable | None = None, compared: int = 1
) -> LineBatch:
    """Check lines against ``slice_line``, and the distances along them.

    Lines that start in a cell give the points and nodal values ``slice_line``
    gives; at least *compared* of them. The distances go up, and a line that
    reached its end ends there. With *field*, the values are that field.

    Returns:
        The batch.
    """
    batch = _batch(ds, starts, ends, variables=["f"])
    seen = 0
    for k in range(len(batch)):
        points, f = batch.points[batch.line(k)], batch.values["f"][batch.line(k)]
        distance = batch.distance[batch.line(k)]
        assert np.all(np.diff(distance) > 0), k
        if batch.status[k] == "end":
            length = np.linalg.norm(ends[k] - starts[k])
            assert distance[-1] == pytest.approx(length, rel=1e-12)
            np.testing.assert_allclose(points[-1], ends[k], atol=1e-12)
        if field is not None and len(points):
            np.testing.assert_allclose(f, field(*points.T), atol=1e-12)
        if batch.status[k] == "outside":
            continue
        reference = _reference(ds, starts[k], ends[k], ("f",))
        if reference is None:
            continue
        seen += 1
        np.testing.assert_allclose(points, reference[0], atol=1e-12)
        np.testing.assert_allclose(f, reference[1]["f"], atol=1e-12)
    assert seen >= compared
    return batch


class TestSameAsSliceLine:
    """Random lines give the points and values of ``slice_line``."""

    @pytest.mark.parametrize("kind", ["ordered", "fe", "simplex", "poly"])
    def test_2d(self, kind: str) -> None:
        """Quadrilaterals, triangles and polygons, ordered or not."""
        starts, ends = _random_lines(50, [0.1, 0.1], [0.9, 0.9])
        _check_lines(_mesh(kind, 2), starts, ends, compared=50)

    @pytest.mark.parametrize("kind", ["ordered", "fe", "simplex", "mixed", "poly"])
    def test_3d(self, kind: str) -> None:
        """Bricks with faces that are not planar, tetrahedra, prisms, polyhedra."""
        starts, ends = _random_lines(50, [0.1] * 3, [0.9] * 3)
        _check_lines(_mesh(kind, 3), starts, ends, compared=50)

    @pytest.mark.parametrize("kind", ["ordered", "simplex", "poly"])
    def test_cell_centered(self, kind: str) -> None:
        """A cell-centered value is that of the cell of each piece."""
        ds = _mesh(kind, 3)
        starts, ends = _random_lines(20, [0.1] * 3, [0.9] * 3, seed=4)
        batch = _batch(ds, starts, ends, variables=["c"])
        for k in range(len(batch)):
            reference = ds.slice_line(starts[k], ends[k]).zones[0]
            points = np.column_stack([np.asarray(reference[n]) for n in "xyz"])
            pieces = np.asarray(reference["c"])
            # Pieces of no length, where the line goes through a node, have none
            kept = np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12
            np.testing.assert_array_equal(
                batch.values["c"][batch.piece(k)], pieces[kept]
            )

    @pytest.mark.parametrize(
        ("builder", "low", "high"),
        [
            (create_femixed_block, [0.1] * 3, [3.9] * 3),
            (create_femixed_volume, [0.05] * 3, [3.95, 0.95, 0.95]),
        ],
    )
    def test_femixed(self, builder: Callable, low: list, high: list) -> None:
        """Every 3-D shape: tetrahedra, pyramids, prisms and hexahedra."""
        ds = probes._femixed(builder, *([4] if builder is create_femixed_block else []))
        _check_lines(ds, *_random_lines(60, low, high, seed=5), field=_linear)

    @pytest.mark.parametrize(
        "builder", [create_polyhedron_cube_pair, create_polyhedron_mixed_faces]
    )
    def test_polyhedra(self, builder: Callable) -> None:
        """Polyhedra with faces of several node counts."""
        ds = probes._polyhedra(builder)
        low = np.array([float(np.min(ds.zones[0][n])) for n in "xyz"])
        high = np.array([float(np.max(ds.zones[0][n])) for n in "xyz"])
        margin = 0.05 * (high - low)
        starts, ends = _random_lines(60, low + margin, high - margin, seed=5)
        _check_lines(ds, starts, ends, field=_linear)

    def test_polygons(self) -> None:
        """Polygons of many sides."""
        x, y, faces, left, right = create_poly_bconn_fine()
        ds = Dataset()
        ds.create_poly_zone(
            zone_type="FEPOLYGON",
            data={"x": x, "y": y, "f": _linear(x, y)},
            face_nodes=faces,
            face_left_elements=left,
            face_right_elements=right,
        )
        ds.set_grid("x", "y")
        low, high = np.array([x.min(), y.min()]), np.array([x.max(), y.max()])
        margin = 0.05 * (high - low)
        starts, ends = _random_lines(60, low + margin, high - margin, seed=5)
        _check_lines(ds, starts, ends, field=_linear, compared=60)


class TestConcave:
    """Concave cells: a line leaves and comes back into one cell."""

    def test_u_polygon(self) -> None:
        """Across the opening of a U, the line leaves and comes back."""
        ds = probes._u_polygon()
        starts = np.array([[0.5, 1.5], [0.5, 0.5], [1.5, 0.5]])
        ends = np.array([[2.5, 1.5], [2.5, 0.5], [1.4, 1.5]])
        batch = _check_lines(ds, starts, ends, field=_linear)
        assert batch.status.tolist() == ["end", "end", "left"]
        np.testing.assert_allclose(batch.points[batch.line(0)][:, 0], [0.5, 1, 2, 2.5])
        # The piece across the opening has no cell
        cells = _batch(ds, starts, ends, variables=["p"]).values["p"]
        np.testing.assert_array_equal(cells[:3], [7.0, np.nan, 7.0])

    @pytest.mark.parametrize(
        ("split", "shift", "second"),
        [(False, 0.0, False), (True, 0.0, False), (True, 0.0, True)],
    )
    def test_u_prism(self, split: bool, shift: float, second: bool) -> None:
        """A U polyhedron, faces of 8 nodes with some in line, cut four times."""
        ds = probes._u_prism(split=split, shift=shift, second=second)
        starts, ends = _random_lines(40, [0.05] * 3, [2.95, 1.95, 0.95], seed=5)
        # Down through the bottom face, and across the opening
        starts = np.r_[starts, [[0.5, 1.5, 0.9], [0.5, 1.5, 0.5], [1.5, 0.5, 0.95]]]
        ends = np.r_[ends, [[2.5, 1.5, 0.1], [2.5, 1.5, 0.5], [1.5, 0.5, 0.05]]]
        _check_lines(ds, starts, ends, field=_linear, compared=20)


class TestNodesAndEdges:
    """Lines through nodes and along edges and faces, as along a grid line."""

    @pytest.mark.parametrize("kind", ["ordered", "fe", "poly"])
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_grid_lines(self, kind: str, dimension: int) -> None:
        """Along grid lines, diagonals through nodes, from and to nodes."""
        counts = (6, 5, 4)[:dimension]
        nodes = np.meshgrid(*[np.linspace(0, 1, n) for n in counts], indexing="ij")
        names = ("x", "y", "z")[:dimension]
        ds = Dataset()
        zone = ds.create_ordered_zone(
            data={**dict(zip(names, nodes, strict=True)), "f": _wavy(*nodes)}
        )
        ds.set_grid(*names)
        if kind != "ordered":
            fe = zone.to_fe()
            data = {n: np.asarray(fe[n]) for n in (*names, "f")}
            ds = Dataset()
            if kind == "fe":
                ds.create_fe_zone(
                    zone_type=fe.zone_type, data=data, node_map=np.asarray(fe.node_map)
                )
            else:
                _add_poly(
                    ds,
                    {**data, "c": np.zeros(fe.num_elements)},
                    np.asarray(fe.node_map),
                    dimension,
                )
            ds.set_grid(*names)
        if dimension == 2:
            starts = [(0, 0.25), (0.2, 0), (0, 0), (0, 0.5), (0.2, 0.25), (1, 1)]
            ends = [(1, 0.25), (0.2, 1), (1, 1), (1, 0.5), (0.8, 0.75), (0, 0)]
        else:
            third = 1 / 3
            starts = [
                (0, 0.25, third),
                (0.2, 0, 0),
                (0, 0, 0),
                (0, 0.5, 0.5),
                (0.2, 0.25, third),
                (1, 1, 1),
                (0.2, 0.3, 0),
            ]
            ends = [
                (1, 0.25, third),
                (0.2, 1, 0),
                (1, 1, 1),
                (1, 0.5, 0.5),
                (0.8, 0.75, third),
                (0, 0, 0),
                (0.7, 0.9, 0),
            ]
        starts, ends = np.array(starts, dtype=float), np.array(ends, dtype=float)
        batch = _check_lines(ds, starts, ends, compared=len(starts))
        assert (batch.status == "end").all()
        for k in range(len(batch)):
            pieces = np.diff(batch.distance[batch.line(k)])
            assert pieces.sum() == pytest.approx(np.linalg.norm(ends[k] - starts[k]))


# ======================================================================================
# Zones, and walls
# ======================================================================================


def _u_blocks(dimension: int) -> Dataset:
    """Return a U of three ordered zones: two arms and the bottom between them."""
    ds = Dataset()
    for x0, x1, top in ((0, 1, 3), (1, 2, 1), (2, 3, 3)):
        axes = [np.linspace(x0, x1, 4), np.linspace(0, top, 3 * top + 1)]
        if dimension == 3:
            axes.append(np.linspace(0, 1, 3))
        nodes = np.meshgrid(*axes, indexing="ij")
        cells = tuple(n - 1 for n in nodes[0].shape)
        names = ("x", "y", "z")[:dimension]
        ds.create_ordered_zone(
            title=f"x {x0} to {x1}",
            data={
                **dict(zip(names, nodes, strict=True)),
                "f": _linear(*nodes),
                "c": np.full(cells, 7.0),
            },
            locations={"c": "cell"},
        )
    ds.set_grid(*names)
    return ds


class TestZones:
    """Lines go on into other zones, and back in around a concave wall."""

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("fe", [False, True])
    def test_u(self, dimension: int, fe: bool) -> None:
        """Through the three zones of a U, and across its opening."""
        ds = _u_blocks(dimension)
        if fe:
            ds = ds.to_fe()
        z = [0.4] if dimension == 3 else []
        starts = np.array([
            [0.5, 2.0, *z],
            [0.5, 0.5, *z],
            [2.9, 2.9, *z],
            [0.5, 2.0, *z],
        ])
        ends = np.array([
            [2.5, 2.0, *z],
            [2.5, 0.5, *z],
            [0.1, 0.2, *z],
            [1.5, 2.0, *z],
        ])
        batch = _batch(ds, starts, ends)
        assert batch.status.tolist() == ["end", "end", "end", "left"]
        np.testing.assert_allclose(
            batch.points[batch.line(0)][:, 0], [0.5, 2 / 3, 1, 2, 7 / 3, 2.5]
        )
        np.testing.assert_allclose(batch.values["f"], _linear(*batch.points.T))
        for k in range(len(batch)):
            assert np.all(np.diff(batch.distance[batch.line(k)]) > 0)
        cells = batch.values["c"]
        # No cell across the opening, cells everywhere else
        np.testing.assert_array_equal(cells[batch.piece(0)], [7, 7, np.nan, 7, 7])
        assert not np.isnan(cells[batch.piece(1)]).any()
        assert np.isnan(cells[batch.piece(2)]).sum() == 1
        # A line that leaves for good ends where it leaves
        np.testing.assert_allclose(batch.points[batch.line(3)][-1], [1, 2, *z])

    def test_outside(self) -> None:
        """A start in no cell gives no point."""
        batch = _batch(_u_blocks(2), [[1.5, 2.0], [-1, 0.5]], [[2.5, 2.5], [0.5, 0.5]])
        assert batch.status.tolist() == ["outside", "outside"]
        assert len(batch.distance) == 0
        np.testing.assert_array_equal(batch.offsets, [0, 0, 0])


def _wall(cells_along: int = 200, cells_up: int = 80) -> Dataset:
    """Return a curved wall, cells of aspect ratio up to 10^4, in single precision.

    Nodes along the wall are at ``x`` 0 to 10, the wall rising to 0.3 in the
    middle; the first cell off the wall is about 10^-5 high.
    """
    s = np.linspace(0, 1, cells_along + 1)
    eta = np.expm1(np.linspace(0, 1, cells_up + 1) * 12) / np.expm1(12)
    xw, yw = 10 * s, 0.3 * np.sin(np.pi * s)
    tangent = np.column_stack([np.gradient(xw), np.gradient(yw)])
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    x = xw[:, None] + 2 * eta[None, :] * normal[:, :1]
    y = yw[:, None] + 2 * eta[None, :] * normal[:, 1:]
    ds = Dataset()
    ds.create_ordered_zone(
        data={
            "x": x.astype(np.float32),
            "y": y.astype(np.float32),
            "f": np.tanh(50 * eta)[None, :] * np.ones((cells_along + 1, 1)),
        }
    )
    ds.set_grid("x", "y")
    return ds


class TestWall:
    """Lines from a curved wall, in single precision."""

    def test_wall_normals(self) -> None:
        """Lines from the wall nodes, normal to it, as ``slice_line`` within float32."""
        ds = _wall()
        zone = ds.zones[0]
        wall = np.column_stack([
            np.asarray(zone["x"])[:, 0],
            np.asarray(zone["y"])[:, 0],
        ]).astype(np.float64)[5:-5:7]
        tangent = np.gradient(wall, axis=0)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        ends = wall + 1.5 * normal
        batch = _batch(ds, wall, ends)
        assert (batch.status == "end").all()
        for k in range(len(batch)):
            distance = batch.distance[batch.line(k)]
            assert np.all(np.diff(distance) > 0)
            assert distance[-1] - distance[0] == pytest.approx(1.5 - distance[0])
            # The same points, as slice_line gives them in float32
            reference = ds.slice_line(wall[k], ends[k]).zones[0]
            theirs = np.column_stack([
                np.asarray(reference["x"]),
                np.asarray(reference["y"]),
            ])
            theirs = theirs[np.r_[True, np.any(np.diff(theirs, axis=0) != 0, axis=1)]]
            mine = batch.points[batch.line(k)].astype(np.float32)
            mine = mine[np.r_[True, np.any(np.diff(mine, axis=0) != 0, axis=1)]]
            np.testing.assert_array_equal(mine, theirs)

    def test_start_just_outside(self) -> None:
        """A start a little below the wall starts on it."""
        ds = _wall()
        start = np.array([[5.0, 0.3 - 1e-7]])
        batch = _batch(ds, start, [[5.0, 1.0]])
        assert batch.status.tolist() == ["end"]
        distance = batch.distance
        assert 0 < distance[0] < 1e-6
        np.testing.assert_allclose(batch.points[0], [5.0, 0.3], atol=1e-6)


# ======================================================================================
# Batches
# ======================================================================================


class TestBatches:
    """Batches, extend, to_dataset, start cells and errors."""

    def test_batches(self) -> None:
        """Lines in batches give what they give in one."""
        ds = _mesh("ordered", 3)
        starts, ends = _random_lines(10, [0.1] * 3, [0.9] * 3)
        whole = _batch(ds, starts, ends)
        parts = list(ds.slice_lines(starts, ends, batch=3))
        assert [len(p) for p in parts] == [3, 3, 3, 1]
        assert np.concatenate([p.lines for p in parts]).tolist() == list(range(10))
        np.testing.assert_array_equal(
            np.concatenate([p.points for p in parts]), whole.points
        )
        np.testing.assert_array_equal(
            np.concatenate([p.values["c"] for p in parts]), whole.values["c"]
        )

    def test_extend(self) -> None:
        """Lines go on from where they ended, as a line of both lengths.

        The end of the first part is no point of the whole line.
        """
        ds = _mesh("ordered", 2)
        starts = np.array([[0.1, 0.2], [0.15, 0.9]])
        middle = np.array([[0.5, 0.5], [0.5, 0.6]])
        ends = 2 * middle - starts
        first = _batch(ds, starts, middle)
        second = first.extend(ends)
        whole = _batch(ds, starts, ends)
        for k in range(2):
            joined = np.r_[
                first.points[first.line(k)][:-1], second.points[second.line(k)][1:]
            ]
            np.testing.assert_allclose(joined, whole.points[whole.line(k)], atol=1e-12)
        with pytest.raises(ValueError, match="one end per line"):
            first.extend(ends[:1])

    def test_to_dataset(self) -> None:
        """One I-ordered zone per line, with distance, cell values per piece."""
        ds = _mesh("ordered", 2)
        batch = _batch(ds, [[0.1, 0.2], [2.0, 2.0]], [[0.9, 0.7], [3.0, 3.0]])
        out = batch.to_dataset()
        assert [z.title for z in out.zones] == ["line 0"]
        zone = out.zones[0]
        assert tuple(out.grid) == ("x", "y")
        assert zone.dimensions[0] == len(batch.distance)
        np.testing.assert_array_equal(np.asarray(zone["distance"]), batch.distance)
        np.testing.assert_array_equal(np.asarray(zone["c"]), batch.values["c"])

    def test_cells(self) -> None:
        """Start cells given are used; a wrong one, or -1, is searched for."""
        ds = _u_blocks(2)
        starts = np.array([[0.5, 2.0], [0.5, 0.5], [2.5, 0.5]])
        ends = np.array([[2.5, 2.0], [2.5, 0.5], [2.5, 2.5]])
        found = _batch(ds, starts, ends)
        right = np.array([[0, 19], [0, -1], [1, 0]])  # the last: a wrong cell
        given = _batch(ds, starts, ends, cells=right)
        np.testing.assert_array_equal(given.points, found.points)
        with pytest.raises(ValueError, match="pairs"):
            next(ds.slice_lines(starts, ends, cells=[1, 2, 3]))
        one = _batch(ds, starts[:1], ends[:1], zones=[0], cells=[19])
        assert one.status.tolist() == ["left"]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"starts": [[0.1, 0.1]], "ends": [[0.1, 0.1]]}, "two different points"),
            ({"starts": [[0.1, 0.1]], "ends": [[0.2, 0.2], [0.3, 0.3]]}, "one end"),
            ({"variables": ["nope"]}, "Unknown variables"),
            ({"batch": 0}, "at least 1"),
            ({"cells": [[5, 0]]}, "do not go through"),
        ],
    )
    def test_errors(self, kwargs: dict, match: str) -> None:
        """Lines that do not fit raise ``ValueError``."""
        ds = _mesh("ordered", 2)
        arguments = {"starts": [[0.1, 0.1]], "ends": [[0.9, 0.8]], **kwargs}
        with pytest.raises(ValueError, match=match):
            next(ds.slice_lines(**arguments))

    def test_times(self) -> None:
        """Zones of several times need zones= to pick one."""
        ds = Dataset()
        x, y = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 3), indexing="ij")
        for time in (1.0, 2.0):
            ds.create_ordered_zone(
                data={"x": x, "y": y, "f": x + time}, solution_time=time, strand_id=1
            )
        ds.set_grid("x", "y")
        with pytest.raises(ValueError, match="2 times"):
            next(ds.slice_lines([[0.1, 0.1]], [[0.9, 0.8]]))
        batch = _batch(ds, [[0.1, 0.1]], [[0.9, 0.8]], zones=[1])
        np.testing.assert_allclose(batch.values["f"], batch.points[:, 0] + 2.0)


class TestCells:
    """The cells of a grid are made once, and go with their dataset."""

    def test_made_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A second call uses the cells and neighbors of the first."""
        from tecio import _lines

        made = []
        mesh = _lines.Mesh
        monkeypatch.setattr(_lines, "Mesh", lambda *a: made.append(1) or mesh(*a))
        ds = _mesh("fe", 3)
        starts, ends = _random_lines(5, [0.1] * 3, [0.9] * 3)
        _batch(ds, starts, ends)
        _batch(ds, starts, ends)
        assert len(made) == 1

    def test_released(self) -> None:
        """The cells go with the dataset, and its arrays with them."""
        ds = _mesh("fe", 3)
        _batch(ds, *_random_lines(5, [0.1] * 3, [0.9] * 3))
        grid = weakref.ref(ds.zones[0]._vars[0]._values)
        del ds
        gc.collect()
        assert grid() is None

    def test_memory_of_variables(self) -> None:
        """Variables are not copied: memory grows with the points, not the zone."""
        n = 300
        x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
        peaks = []
        for count in (1, 6):
            ds = Dataset()
            data = {"x": x.copy(), "y": y.copy()}
            for k in range(count):
                data[f"v{k}"] = (x + k).astype(np.float32)
            ds.create_ordered_zone(data=data)
            ds.set_grid("x", "y")
            starts, ends = _random_lines(10, [0.1, 0.1], [0.9, 0.9])
            _batch(ds, starts, ends)  # cells made before measuring
            tracemalloc.start()
            _batch(ds, starts, ends)
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        # A float64 copy of five more variables would be 5 * 8 * 300^2, 3.6 MB
        assert peaks[1] - peaks[0] < 1_000_000


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
