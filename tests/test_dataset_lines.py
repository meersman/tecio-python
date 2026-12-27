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
* Thin cells, and coordinates far from 0.
* The cells of a grid are made once a call, and go with its batches.

Run directly:

    $ python tests/test_dataset_lines.py -v
"""

from __future__ import annotations

import gc
import sys
import tracemalloc
import warnings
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
    ds: Dataset, start, end, names: tuple[str, ...], atol: float = 1e-12
) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray[np.float64]]] | None:
    """Return the points and values of ``slice_line``, pieces of no length dropped.

    Points within *atol* are one point.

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
    keep = np.r_[True, np.diff(distance[order]) > atol]
    points = points[order][keep]
    if np.linalg.norm(points[0] - start) > atol:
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


class TestBoundary:
    """Lines along the outer edges and faces of the zones, either way."""

    @staticmethod
    def _cube(dimension: int, fe: bool) -> Dataset:
        nodes = np.meshgrid(*[np.array([0.0, 0.5, 1.0])] * dimension, indexing="ij")
        names = ("x", "y", "z")[:dimension]
        ds = Dataset()
        ds.create_ordered_zone(
            data={**dict(zip(names, nodes, strict=True)), "f": _linear(*nodes)}
        )
        ds.set_grid(*names)
        return ds.to_fe() if fe else ds

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("fe", [False, True])
    def test_along_boundary(self, dimension: int, fe: bool) -> None:
        """Along every side, an edge and a slanted line in a face, both ways.

        Demonstrates:
        - The side of the line's planes with no cell is turned, as
          ``slice_line`` takes the cells along the boundary
        - A line from outside the zones along a face is still outside
        """
        ds = self._cube(dimension, fe)
        if dimension == 2:
            pairs = [
                ([0.2, 0.0], [0.8, 0.0]),
                ([0.0, 0.2], [0.0, 0.8]),
                ([1.0, 0.2], [1.0, 0.8]),
                ([0.2, 1.0], [0.8, 1.0]),
            ]
        else:
            pairs = [
                ([0.2, 0.0, 0.3], [0.8, 0.0, 0.3]),
                ([0.2, 0.3, 1.0], [0.8, 0.3, 1.0]),
                ([0.0, 0.2, 0.7], [0.0, 0.8, 0.7]),
                ([0.2, 0.0, 0.0], [0.8, 0.0, 0.0]),
                ([1.0, 1.0, 0.2], [1.0, 1.0, 0.8]),
                ([0.2, 0.0, 0.2], [0.8, 0.0, 0.9]),
            ]
        starts = np.array([a for a, b in pairs] + [b for a, b in pairs])
        ends = np.array([b for a, b in pairs] + [a for a, b in pairs])
        batch = _check_lines(ds, starts, ends, _linear, compared=len(starts))
        assert (batch.status == "end").all()
        outside = [-0.5, 0.0, 0.3][:dimension]
        late = _batch(ds, [outside], [[0.8, 0.0, 0.3][:dimension]])
        assert late.status.tolist() == ["outside"]

    def test_leaving_along_boundary(self) -> None:
        """A line along the boundary past the zones ends where it leaves them."""
        ds = self._cube(2, False)
        batch = _batch(ds, [[0.8, 0.0], [0.8, 0.0]], [[1.5, 0.0], [-1.0, 0.0]])
        assert batch.status.tolist() == ["left", "left"]
        np.testing.assert_allclose(batch.points[batch.line(0)][:, 0], [0.8, 1.0])
        np.testing.assert_allclose(batch.points[batch.line(1)][:, 0], [0.8, 0.5, 0.0])

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("fe", [False, True])
    @pytest.mark.parametrize("below", [False, True])
    @pytest.mark.parametrize("past", [False, True])
    def test_into_block_along_boundary(
        self, dimension: int, fe: bool, below: bool, past: bool
    ) -> None:
        """A line inside one block, along the boundary of the next, both ways.

        Demonstrates:
        - Blocks x = 0 to 1, y = -1 to 1 and x = 1 to 2, y = 0 to 1 (or -1 to 0):
          a line along y = 0 goes on into the second block with the sides of its
          planes turned there, as ``slice_line`` takes the cells along the boundary
        - In 3-D along a face and a grid line in it, and along an edge
        - With a third block, x = 2 to 3, y = -1 to 1, and lines to x = 2.8: the
          second block, along whose boundary the line goes, comes before the
          third, not skipped as a gap
        """
        ds = Dataset()
        names = ("x", "y", "z")[:dimension]
        blocks = [(0.0, -1.0, 1.0), (1.0, -float(below), float(not below))]
        if past:
            blocks.append((2.0, -1.0, 1.0))
        for x0, y0, y1 in blocks:
            axes = [
                np.linspace(x0, x0 + 1, 3),
                np.linspace(y0, y1, 3 if y1 - y0 < 2 else 5),
            ]
            if dimension == 3:
                axes.append(np.linspace(0, 1, 3))
            nodes = np.meshgrid(*axes, indexing="ij")
            ds.create_ordered_zone(
                data={**dict(zip(names, nodes, strict=True)), "f": _linear(*nodes)}
            )
        ds.set_grid(*names)
        if fe:
            ds = ds.to_fe()
        end = 2.8 if past else 1.8
        pairs = [
            ([0.2, 0.0, z][:dimension], [end, 0.0, z][:dimension])
            for z in ([0.0] if dimension == 2 else [0.3, 0.5, 0.0])
        ]
        starts = np.array([a for a, b in pairs] + [b for a, b in pairs])
        ends = np.array([b for a, b in pairs] + [a for a, b in pairs])
        batch = _check_lines(ds, starts, ends, _linear, compared=len(starts))
        assert (batch.status == "end").all()
        expected = (
            [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 2.8] if past else [0.2, 0.5, 1.0, 1.5, 1.8]
        )
        np.testing.assert_allclose(batch.points[batch.line(0)][:, 0], expected)

    @pytest.mark.parametrize("fe", [False, True])
    @pytest.mark.parametrize("middle", [(-1, -1), (-1, 1), (1, -1), (1, 1)])
    @pytest.mark.parametrize("last", [(-1, -1), (-1, 1), (1, -1), (1, 1)])
    def test_blocks_at_corners(
        self, fe: bool, middle: tuple[int, int], last: tuple[int, int]
    ) -> None:
        """A line along the edges of blocks on different sides of it, both ways.

        Demonstrates:
        - A block around the x axis, then blocks of one cell at x = 2 to 3 and 4 to
          5, each in a quadrant of y and z with an edge on the axis: a line along
          the axis goes through all three, each turn of the sides of its planes
          tried from the sides it had, whichever was tried before
        """
        ds = Dataset()
        quadrant = {-1: [-1.0, 0.0], 1: [0.0, 1.0]}
        boxes = [
            ([0.0, 1.0], [-0.5, 0.5], [-0.5, 0.5]),
            ([2.0, 3.0], quadrant[middle[0]], quadrant[middle[1]]),
            ([4.0, 5.0], quadrant[last[0]], quadrant[last[1]]),
        ]
        for box in boxes:
            nodes = np.meshgrid(*[np.array(r) for r in box], indexing="ij")
            ds.create_ordered_zone(
                data={**dict(zip("xyz", nodes, strict=True)), "f": _linear(*nodes)}
            )
        ds.set_grid("x", "y", "z")
        if fe:
            ds = ds.to_fe()
        starts = np.array([[0.2, 0.0, 0.0], [4.8, 0.0, 0.0]])
        batch = _check_lines(ds, starts, starts[::-1], _linear, compared=2)
        assert (batch.status == "end").all()
        np.testing.assert_allclose(
            batch.points[batch.line(0)][:, 0], [0.2, 1.0, 2.0, 3.0, 4.0, 4.8]
        )


# A step in a wall, one zone: lower left, upper left and upper right of y = 0
_STEP = ((0.0, 1.0, -1.0, 0.0), (0.0, 1.0, 0.0, 1.0), (1.0, 2.0, 0.0, 1.0))
# Stairs: a row above y = 0, and cells below it every other one
_STAIRS = (
    (0.0, 1.0, -1.0, 0.0),
    (2.0, 3.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 1.0),
    (1.0, 2.0, 0.0, 1.0),
    (2.0, 3.0, 0.0, 1.0),
    (3.0, 4.0, 0.0, 1.0),
)


def _boxes(
    boxes, values, dimension: int, kind: str = "fe", flip: bool = False
) -> Dataset:
    """Return one zone of rectangles ``(x0, x1, y0, y1)``, bricks over z = 0 to 1.

    Nodes are merged; nodal ``f`` is linear, cell ``c`` is *values*. *flip*
    mirrors y, keeping the cells right-handed. *kind* is ``"fe"``, ``"poly"``,
    or ``"mixed"``: the last cell split in two triangles or prisms.
    """
    points: dict[tuple[float, ...], int] = {}
    maps = []
    for x0, x1, y0, y1 in boxes:
        ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        layers = [()] if dimension == 2 else [(0.0,), (1.0,)]
        maps.append([
            points.setdefault((*p, *z), len(points)) for z in layers for p in ring
        ])
    xyz = np.array(list(points), dtype=np.float64)
    maps = np.array(maps)
    if flip:
        xyz[:, 1] *= -1
        maps = maps[:, [0, 3, 2, 1] if dimension == 2 else [0, 3, 2, 1, 4, 7, 6, 5]]
    names = ("x", "y", "z")[:dimension]
    data = {**dict(zip(names, xyz.T, strict=True)), "f": _linear(*xyz.T)}
    data["c"] = np.asarray(values, dtype=np.float64)
    ds = Dataset()
    if kind == "poly":
        _add_poly(ds, data, maps, dimension)
    elif kind == "mixed":
        split = (
            [[0, 1, 2], [0, 2, 3]]
            if dimension == 2
            else [
                [0, 1, 2, 4, 5, 6],
                [0, 2, 3, 4, 6, 7],
            ]
        )
        last = maps[-1][np.array(split)]
        data["c"] = np.r_[data["c"][:-1], data["c"][-1], data["c"][-1]]
        ds.create_femixed_zone(
            data=data,
            cell_shapes=["QUADRILATERAL", "TRIANGLE"]
            if dimension == 2
            else ["HEXAHEDRON", "PRISM"],
            node_maps=[maps[:-1], last],
            locations={"c": "cell"},
        )
    else:
        ds.create_fe_zone(
            zone_type="FEQUADRILATERAL" if dimension == 2 else "FEBRICK",
            data=data,
            node_map=maps,
            locations={"c": "cell"},
        )
    ds.set_grid(*names)
    return ds


def _both(ds: Dataset, start, end, x, c, status: str = "end") -> None:
    """Check both APIs give the points at *x* along the line and cell values *c*.

    ``slice_lines`` ends with *status*; ``slice_line`` gives one piece. The
    points are on the line, in order, none repeated, with ``f`` linear there.
    """
    start, end = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    unit = (end - start) / np.linalg.norm(end - start)
    batch = _batch(ds, [start], [end], variables=["f", "c"])
    assert batch.status.tolist() == [status]
    points = batch.points[batch.line(0)]
    distance = batch.distance[batch.line(0)]
    assert np.all(np.diff(distance) > 0)
    np.testing.assert_allclose(points, start + distance[:, None] * unit, atol=1e-12)
    np.testing.assert_allclose(points[:, 0], x, atol=1e-12)
    np.testing.assert_allclose(batch.values["f"][batch.line(0)], _linear(*points.T))
    assert batch.values["c"][batch.piece(0)].tolist() == c
    pieces = ds.slice_line(start, end).zones
    assert len(pieces) == 1
    line = pieces[0]
    np.testing.assert_allclose(np.asarray(line["x"]), x, atol=1e-12)
    assert np.asarray(line["c"]).tolist() == c


class TestSteps:
    """Lines along a wall with a step in one zone: the side with cells goes on.

    A line along a face takes the cell on one side, the negative side of its
    planes, where there is one, and the cell on the other side where not, so
    the whole line is found either way along it. Each piece has the value of
    its cell, never a mean of the two.
    """

    @pytest.mark.parametrize("kind", ["fe", "poly", "mixed"])
    @pytest.mark.parametrize("flip", [False, True])
    def test_2d(self, kind: str, flip: bool) -> None:
        """Lower left 10, upper left 20, upper right 30; mirrored, 20 and 10 swap.

        Forward the line takes the cell below it where there is one, backward
        the one above.
        """
        ds = _boxes(_STEP, [10, 20, 30], 2, kind, flip)
        below, above = (20, 10) if flip else (10, 20)
        _both(ds, [0.2, 0.0], [1.8, 0.0], [0.2, 1.0, 1.8], [below, 30])
        _both(ds, [1.8, 0.0], [0.2, 0.0], [1.8, 1.0, 0.2], [30, above])

    @pytest.mark.parametrize("kind", ["fe", "poly", "mixed"])
    @pytest.mark.parametrize("flip", [False, True])
    def test_3d(self, kind: str, flip: bool) -> None:
        """The step extruded over z = 0 to 1, the line at z = 0.5, either way."""
        ds = _boxes(_STEP, [10, 20, 30], 3, kind, flip)
        left = 10 if flip else 20
        _both(ds, [0.2, 0.0, 0.5], [1.8, 0.0, 0.5], [0.2, 1.0, 1.8], [left, 30])
        _both(ds, [1.8, 0.0, 0.5], [0.2, 0.0, 0.5], [1.8, 1.0, 0.2], [30, left])

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_near_step(self, dimension: int) -> None:
        """Just above the step the line is in the upper cells, just below it ends.

        Demonstrates:
        - y = +1e-3: through the upper left and upper right cells, either way
        - y = -1e-3: in the lower left cell only, ending at x = 1; from x = 1.8,
          outside the zone, ``slice_lines`` says so and ``slice_line`` clips
        """
        ds = _boxes(_STEP, [10, 20, 30], dimension)
        z = [0.5] if dimension == 3 else []
        _both(ds, [0.2, 1e-3, *z], [1.8, 1e-3, *z], [0.2, 1.0, 1.8], [20, 30])
        _both(ds, [1.8, 1e-3, *z], [0.2, 1e-3, *z], [1.8, 1.0, 0.2], [30, 20])
        _both(ds, [0.2, -1e-3, *z], [1.8, -1e-3, *z], [0.2, 1.0], [10], "left")
        batch = _batch(ds, [[1.8, -1e-3, *z]], [[0.2, -1e-3, *z]])
        assert batch.status.tolist() == ["outside"]
        line = ds.slice_line([1.8, -1e-3, *z], [0.2, -1e-3, *z]).zones[0]
        np.testing.assert_allclose(np.asarray(line["x"]), [1.0, 0.2])

    @pytest.mark.parametrize(
        ("dimension", "flip"), [(2, False), (2, True), (3, False), (3, True)]
    )
    def test_mixed_batch(self, dimension: int, flip: bool) -> None:
        """Lines that turn their planes and lines that leave, in one batch.

        Along the step, and in the lower left cell 0.1 and 0.2 from it, which
        leave at x = 1: each line as when alone.
        """
        ds = _boxes(_STEP, [10, 20, 30], dimension, flip=flip)
        side = 1.0 if flip else -1.0
        z = [0.5] if dimension == 3 else []
        starts = np.array([[0.2, y * side, *z] for y in (0.0, 0.1, 0.2)])
        ends = starts.copy()
        ends[:, 0] = 1.8
        batch = _batch(ds, starts, ends, variables=["c"])
        assert batch.status.tolist() == ["end", "left", "left"]
        for k in range(3):
            alone = _batch(ds, starts[k : k + 1], ends[k : k + 1], variables=["c"])
            np.testing.assert_array_equal(batch.points[batch.line(k)], alone.points)
            got = batch.values["c"][batch.piece(k)]
            np.testing.assert_array_equal(got, alone.values["c"])
        np.testing.assert_allclose(batch.points[batch.line(0)][:, 0], [0.2, 1.0, 1.8])
        for k in (1, 2):
            np.testing.assert_allclose(batch.points[batch.line(k)][:, 0], [0.2, 1.0])

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("flip", [False, True])
    def test_stairs(self, dimension: int, flip: bool) -> None:
        """Cells below the line every other one: the side changes at each step.

        The line goes back to the side it takes where there is a cell again: in
        2-D below it forward and above it backward, in 3-D above it both ways.
        Mirroring swaps the values above and below, not the side taken.
        """
        ds = _boxes(_STAIRS, [1, 2, 3, 4, 5, 6], dimension, flip=flip)
        z = [0.5] if dimension == 3 else []
        x = [0.2, 1.0, 2.0, 3.0, 3.8]
        below, above = [1, 4, 2, 6], [3, 4, 5, 6]
        below_back, above_back = [6, 2, 4, 1], [6, 5, 4, 3]
        # The values on the side taken: mirrored, the cells below the line in
        # the stairs are above it
        forward, backward = {
            (2, False): (below, above_back),
            (2, True): (above, below_back),
            (3, False): (above, above_back),
            (3, True): (below, below_back),
        }[dimension, flip]
        _both(ds, [0.2, 0.0, *z], [3.8, 0.0, *z], x, forward)
        _both(ds, [3.8, 0.0, *z], [0.2, 0.0, *z], x[::-1], backward)

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_into_blocks(self, dimension: int) -> None:
        """Along the side of a block between two: the same cells as ``slice_line``.

        Blocks x = 0 to 1 and 2 to 3 over y = -1 to 1, and x = 1 to 2 over y = 0
        to 1, each cell with its own value. A line along y = 0 turns its planes
        to go through the middle block, and turns them back in the third.
        """
        ds = Dataset()
        for x0, y0, base in ((0, -1, 100), (1, 0, 200), (2, -1, 300)):
            ax = [np.linspace(x0, x0 + 1, 3), np.arange(y0, 1.5, 0.5)]
            ax += [np.array([0.0, 1.0])] if dimension == 3 else []
            grid = np.meshgrid(*ax, indexing="ij")
            shape = tuple(n - 1 for n in grid[0].shape)
            cells = np.arange(np.prod(shape), dtype=np.float64).reshape(
                shape, order="F"
            )
            ds.create_ordered_zone(
                data={**dict(zip("xyz", grid, strict=False)), "c": base + cells},
                locations={"c": "cell"},
            )
        ds.set_grid(*"xyz"[:dimension])
        z = [0.5] if dimension == 3 else []
        start, end = np.array([0.2, 0.0, *z]), np.array([2.8, 0.0, *z])
        x = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 2.8]
        forward = (
            [102, 103, 200, 201, 302, 303]
            if dimension == 2
            else [
                104,
                105,
                200,
                201,
                304,
                305,
            ]
        )
        backward = [305, 304, 201, 200, 105, 104]
        for a, b, xs, c in ((start, end, x, forward), (end, start, x[::-1], backward)):
            batch = _batch(ds, [a], [b], variables=["c"])
            assert batch.status.tolist() == ["end"]
            np.testing.assert_allclose(batch.points[:, 0], xs, atol=1e-12)
            assert batch.values["c"].tolist() == c
            (line,) = ds.slice_line(a, b).zones
            np.testing.assert_allclose(np.asarray(line["x"]), xs, atol=1e-12)
            assert np.asarray(line["c"]).tolist() == c

    def test_slice(self) -> None:
        """A plane along the step's wall slices its faces, below and beside the step."""
        for kind in ("fe", "poly", "mixed"):
            ds = _boxes(_STEP, [10, 20, 30], 3, kind)
            out = ds.slice(y=0.0)
            zone = out.zones[0]
            assert sorted(set(np.asarray(zone["c"]).tolist())) == [10.0, 30.0], kind
            x = np.asarray(zone["x"])
            assert x.min() == 0.0 and x.max() == 2.0, kind

    @pytest.mark.parametrize("x0", [0.0, 1e6])
    def test_slice_thin(self, x0: float) -> None:
        """Cells 1e-4 across and 5e-10 thick: moved along x, their faces stay.

        Nodes are at one place within the rounding of each axis on its own.
        """
        ds = _boxes(_STEP, [10, 20, 30], 3)
        zone = ds.zones[0]
        for name, scale, shift in (
            ("x", 1e-4, x0),
            ("y", 1e-4, 0.0),
            ("z", 5e-10, 0.0),
        ):
            zone[name] = np.asarray(zone[name]) * scale + shift
        out = ds.slice(y=0.0).zones[0]
        assert sorted(set(np.asarray(out["c"]).tolist())) == [10.0, 30.0]

    @pytest.mark.parametrize("kind", ["fe", "poly"])
    def test_seam(self, kind: str) -> None:
        """Cells meeting on the plane with nodes of their own there, not merged.

        The face between the lower left and upper left cells is in the plane
        once: a slice has the faces of the lower left and upper right cells, and
        ``slice_line`` no piece twice.
        """
        low = _boxes([(0.0, 1.0, -1.0, 0.0)], [10], 3).zones[0]
        up = _boxes([(0.0, 1.0, 0.0, 1.0), (1.0, 2.0, 0.0, 1.0)], [20, 30], 3).zones[0]
        data = {k: np.r_[np.asarray(low[k]), np.asarray(up[k])] for k in "xyzf"}
        data["c"] = np.array([10.0, 20.0, 30.0])
        maps = np.r_[np.asarray(low.node_map), np.asarray(up.node_map) + low.num_nodes]
        ds = Dataset()
        if kind == "poly":
            _add_poly(ds, data, maps, 3)
        else:
            ds.create_fe_zone(
                zone_type="FEBRICK", data=data, node_map=maps, locations={"c": "cell"}
            )
        ds.set_grid("x", "y", "z")
        assert sorted(np.asarray(ds.slice(y=0.0).zones[0]["c"]).tolist()) == [10, 30]
        for a, b in (([0.2, 0, 0.5], [1.8, 0, 0.5]), ([1.8, 0, 0.5], [0.2, 0, 0.5])):
            (line,) = ds.slice_line(a, b).zones
            x = np.asarray(line["x"])
            assert np.all(np.diff(x) * np.sign(b[0] - a[0]) > 0)
            np.testing.assert_allclose(x[[0, -1]], [a[0], b[0]])

    def test_vertex_only(self) -> None:
        """A line meeting the zone at one vertex only gives no line.

        Two cells touching at (1, 0): the line through it from (1.5, -0.5) to
        (0.5, 0.5) is in neither.
        """
        ds = _boxes([(0.0, 1.0, -1.0, 0.0), (1.0, 2.0, 0.0, 1.0)], [1, 2], 2)
        batch = _batch(ds, [[1.5, -0.5]], [[0.5, 0.5]])
        assert batch.status.tolist() == ["outside"]
        assert not len(ds.slice_line([1.5, -0.5], [0.5, 0.5]).zones)


def _turned_box(angle: float, ordered: bool, x0: float, zones: int = 1) -> Dataset:
    """Return two bricks along x, their cross-section turned by *angle* about x.

    In one zone, or a zone for each brick.
    """
    cos, sin = np.cos(angle), np.sin(angle)
    ds = Dataset()
    edges = np.array([0.0, 1.0, 2.0]) + x0
    for k, part in enumerate([edges] if zones == 1 else [edges[:2], edges[1:]]):
        x, y, z = np.meshgrid(part, [-0.5, 0.5], [-0.5, 0.5], indexing="ij")
        y, z = cos * y - sin * z, sin * y + cos * z
        c = np.arange(1.0, len(part)).reshape(-1, 1, 1) + k
        ds.create_ordered_zone(
            data={"x": x, "y": y, "z": z, "f": _linear(x, y, z), "c": c},
            locations={"c": "cell"},
        )
    ds.set_grid("x", "y", "z")
    return ds if ordered else ds.to_fe()


class TestTurnedBox:
    """Lines along the edges of a box turned about them, as a diamond.

    The first plane through such an edge can touch the box only along it; the
    line is cut by other planes through it. Coordinates from cos and sin are
    off the plane by rounding only.
    """

    @pytest.mark.parametrize("angle", [np.pi / 4, np.pi / 6])
    @pytest.mark.parametrize("ordered", [True, False])
    @pytest.mark.parametrize("x0", [0.0, 1e6])
    @pytest.mark.parametrize("zones", [1, 2])
    def test_edges(self, angle: float, ordered: bool, x0: float, zones: int) -> None:
        """Along every edge either way; in two zones the line goes on into the next."""
        ds = _turned_box(angle, ordered, x0, zones)
        zone = ds.zones[0]
        xyz = np.column_stack([np.asarray(zone[k]).ravel(order="F") for k in "xyz"])
        for corner in xyz[xyz[:, 0] == x0]:
            start, end = corner + [0.2, 0.0, 0.0], corner + [1.8, 0.0, 0.0]
            x = [0.2 + x0, 1.0 + x0, 1.8 + x0]
            _both(ds, start, end, x, [1.0, 2.0])
            _both(ds, end, start, x[::-1], [2.0, 1.0])


def _three_blocks(
    single: bool, ordered: bool, starts: tuple[float, float, float] = (0.0, 2.0, 4.0)
) -> Dataset:
    """Return square bricks at x = 0 to 1 and 4 to 5, a diamond at x = 2 to 3.

    The diamond's cross section has corners (y, z) = (0, 0), (1, 1), (0, 2),
    (-1, 1): a line along y = z = 0 runs along its lowest edge, where a plane
    z = 0 only touches it. In three zones, or one zone whose bricks share no
    nodes; cell ``c`` is 1, 2 and 3, node ``g`` 10, 20 and 30. The blocks
    start at x = *starts* instead if given.
    """
    square = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    diamond = [(0.0, 0.0), (1.0, 1.0), (0.0, 2.0), (-1.0, 1.0)]
    bricks = [
        np.array([(x, y, z) for x in (x0, x0 + 1.0) for y, z in ring])
        for x0, ring in zip(starts, (square, diamond, square), strict=True)
    ]
    ds = Dataset()
    if single:
        xyz = np.concatenate(bricks)
        ds.create_fe_zone(
            zone_type="FEBRICK",
            data={
                **dict(zip("xyz", xyz.T, strict=True)),
                "f": _linear(*xyz.T),
                "g": np.repeat([10.0, 20.0, 30.0], 8),
                "c": np.array([1.0, 2.0, 3.0]),
            },
            node_map=np.arange(24).reshape(3, 8),
            locations={"c": "cell"},
        )
    else:
        for k, brick in enumerate(bricks):
            # (i, j, k): ring corners 0-1 along i, 0-3 along j, x along k
            ring = brick.reshape(2, 4, 3)
            grid = np.stack([
                np.stack([ring[:, 0], ring[:, 3]]),
                np.stack([ring[:, 1], ring[:, 2]]),
            ])
            x, y, z = (grid[..., n] for n in range(3))
            ds.create_ordered_zone(
                data={
                    "x": x,
                    "y": y,
                    "z": z,
                    "f": _linear(x, y, z),
                    "g": np.full(x.shape, 10.0 * (k + 1)),
                    "c": np.full((1, 1, 1), k + 1.0),
                },
                locations={"c": "cell"},
            )
        if not ordered:
            ds = ds.to_fe()
    ds.set_grid("x", "y", "z")
    return ds


class TestTurnedBlock:
    """A turned block met partway along a line: between two blocks, along its edge.

    The line's first plane only touches the middle block; the other planes
    through the line are tried there as at a start, in one zone or several.
    """

    @pytest.mark.parametrize(
        ("single", "ordered"), [(False, True), (False, False), (True, False)]
    )
    @pytest.mark.parametrize("forward", [True, False])
    @pytest.mark.parametrize(
        ("x0", "x1", "x", "c", "pieces"),
        [
            # Through the three blocks
            (
                0.2,
                4.8,
                [0.2, 1.0, 2.0, 3.0, 4.0, 4.8],
                [1.0, np.nan, 2.0, np.nan, 3.0],
                [([0.2, 1.0], [1.0]), ([2.0, 3.0], [2.0]), ([4.0, 4.8], [3.0])],
            ),
            # Within the diamond's edge: no node of it within the line's ends
            (2.2, 2.8, [2.2, 2.8], [2.0], [([2.2, 2.8], [2.0])]),
            # Along the whole edge: its nodes at the line's ends
            (2.0, 3.0, [2.0, 3.0], [2.0], [([2.0, 3.0], [2.0])]),
        ],
        ids=["through", "within", "edge"],
    )
    def test_middle_block(
        self,
        single: bool,
        ordered: bool,
        forward: bool,
        x0: float,
        x1: float,
        x: list[float],
        c: list[float],
        pieces: list[tuple[list[float], list[float]]],
    ) -> None:
        """Both APIs give the points at *x*, the values *c* and the *pieces*."""
        ds = _three_blocks(single, ordered)
        start, end = np.array([x0, 0.0, 0.0]), np.array([x1, 0.0, 0.0])
        if not forward:
            start, end, x, c = end, start, x[::-1], c[::-1]
            pieces = [(xs[::-1], cs) for xs, cs in pieces[::-1]]
        batch = _batch(ds, [start], [end], variables=["f", "c"])
        assert batch.status.tolist() == ["end"]
        points = np.c_[x, np.zeros((len(x), 2))]
        np.testing.assert_allclose(batch.points, points, atol=1e-12)
        np.testing.assert_allclose(batch.values["f"], _linear(*batch.points.T))
        np.testing.assert_array_equal(batch.values["c"], c)
        got = [
            (np.asarray(z["x"]).tolist(), np.asarray(z["c"]).tolist())
            for z in ds.slice_line(start, end).zones
        ]
        got.sort(key=lambda p: p[0][0], reverse=not forward)
        assert len(got) == len(pieces)
        for (got_x, got_c), (want_x, want_c) in zip(got, pieces, strict=True):
            np.testing.assert_allclose(got_x, want_x, atol=1e-12)
            assert got_c == want_c

    @pytest.mark.parametrize(
        ("single", "ordered"), [(False, True), (False, False), (True, False)]
    )
    @pytest.mark.parametrize("forward", [True, False])
    @pytest.mark.parametrize("axis", ["x", "y", "z"])
    @pytest.mark.parametrize(
        ("far", "shift"),
        [(4.0, 0.0), (1e4, 0.0), (1e6, 0.0), (4.0, 1e7), (4.0, 1e8), (4.0, -1e8)],
        ids=["near", "far", "farther", "moved", "moved_more", "moved_back"],
    )
    @pytest.mark.parametrize(
        ("gap", "pieces"),
        [
            # A gap of 1e-6 between the first block and the diamond stays
            (1e-6, [([0.2, 1.0], [10.0, 10.0]), ([1.000001, 1.8], [20.0, 20.0])]),
            # Blocks meeting at x = 1 join there, the value of either: in one
            # zone, cells that share no nodes stay apart
            (0.0, [([0.2, 1.0, 1.8], [10.0, None, 20.0])]),
        ],
        ids=["gap", "meeting"],
    )
    def test_far_block(
        self,
        single: bool,
        ordered: bool,
        forward: bool,
        axis: str,
        far: float,
        shift: float,
        gap: float,
        pieces: list[tuple[list[float], list[float | None]]],
    ) -> None:
        """A block the line misses, far or near, changes nothing of its pieces.

        Nor does moving the mesh and the line by *shift* along x: the 1e-6 gap
        is still many roundings of a coordinate at 1e8. The blocks' x is the
        grid's *axis*, so the line runs along each axis in turn, cut by other
        planes, with the same result.
        """
        starts = (shift, shift + 1.0 + gap, shift + far)
        ds = _three_blocks(single, ordered, starts)
        grid = {"x": ("x", "y", "z"), "y": ("z", "x", "y"), "z": ("y", "z", "x")}
        ds.set_grid(*grid[axis])
        k = grid[axis].index("x")
        start, end = np.zeros(3), np.zeros(3)
        start[k], end[k] = shift + 0.2, shift + 1.8
        if single and gap == 0.0:
            pieces = [([0.2, 1.0], [10.0, 10.0]), ([1.0, 1.8], [20.0, 20.0])]
        pieces = [([shift + x for x in xs], gs) for xs, gs in pieces]
        whole_x = sorted({x for xs, _ in pieces for x in xs})
        atol = 1e-12 + 4 * np.finfo(np.float64).eps * abs(shift)
        if not forward:
            start, end = end, start
            pieces = [(xs[::-1], gs[::-1]) for xs, gs in pieces[::-1]]
        with warnings.catch_warnings():
            # Zones meeting at x = 1 differ in g there
            warnings.simplefilter("ignore", UserWarning)
            zones = ds.slice_line(start, end).zones
        got = [(np.asarray(z["x"]), np.asarray(z["g"])) for z in zones]
        got.sort(key=lambda p: p[0][0], reverse=not forward)
        batch = _batch(ds, [start], [end], variables=["g"])
        assert batch.status.tolist() == ["end"]
        got.append((batch.points[:, k], batch.values["g"]))
        # slice_lines goes on into the touching block: one line
        if not forward:
            whole_x = whole_x[::-1]
        whole = (whole_x, [_g_at(x - shift, gap) for x in whole_x])
        assert len(got) == len(pieces) + 1
        for (got_x, got_g), (want_x, want_g) in zip(got, [*pieces, whole], strict=True):
            np.testing.assert_allclose(got_x, want_x, rtol=0, atol=atol)
            for g, w in zip(got_g, want_g, strict=True):
                assert g in (10.0, 20.0) if w is None else g == w


def _g_at(x: float, gap: float) -> float | None:
    """Return g of the first block or the diamond at *x*, ``None`` where both are."""
    if gap == 0.0 and abs(x - 1.0) < 1e-9:
        return None
    return 10.0 if x <= 1.0 + 1e-9 else 20.0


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

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("fe", [False, True])
    def test_start_between_zones(self, dimension: int, fe: bool) -> None:
        """A start on the face between two blocks goes into the block ahead.

        Demonstrates:
        - From the face x = 1 into either block, as ``slice_line``
        - From a node of that face, slanted into the second block
        """
        ds = Dataset()
        z = [0.5] if dimension == 3 else []
        for x0 in (0.0, 1.0):
            axes = [
                np.linspace(x0, x0 + 1, 3),
                *[np.linspace(0, 1, 3)] * (dimension - 1),
            ]
            nodes = np.meshgrid(*axes, indexing="ij")
            names = ("x", "y", "z")[:dimension]
            ds.create_ordered_zone(
                data={**dict(zip(names, nodes, strict=True)), "f": _linear(*nodes)}
            )
        ds.set_grid(*("x", "y", "z")[:dimension])
        if fe:
            ds = ds.to_fe()
        starts = np.array([[1.0, 0.5, *z], [1.0, 0.5, *z], [1.0, 0.5, *z]])
        ends = np.array([[1.7, 0.5, *z], [0.3, 0.5, *z], [1.8, 0.9, *z]])
        batch = _check_lines(ds, starts, ends, _linear, compared=3)
        assert batch.status.tolist() == ["end"] * 3
        np.testing.assert_allclose(batch.points[batch.line(0)][:, 0], [1, 1.5, 1.7])
        # A line ending on that face goes on into the next block
        to_face = _batch(ds, [[0.3, 0.5, *z]], [[1.0, 0.5, *z]])
        on = to_face.extend([[1.7, 0.5, *z]])
        assert on.status.tolist() == ["end"]
        np.testing.assert_allclose(on.points[:, 0], [1, 1.5, 1.7])
        np.testing.assert_allclose(on.values["f"], _linear(*on.points.T))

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


class TestThin:
    """Thin cells and coordinates far from 0, as for slices and probes."""

    @pytest.mark.parametrize("ulps", [1, 4, 16])
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_cells_ulps_wide(self, ulps: int, dimension: int) -> None:
        """Cells a few roundings of x = 1e6 wide are each crossed, as ``slice_line``."""
        x0 = 1e6
        x = x0 + np.arange(5) * ulps * np.spacing(x0)
        axes = [x, *[np.array([0.0, 1.0])] * (dimension - 1)]
        nodes = np.meshgrid(*axes, indexing="ij")
        names = ("x", "y", "z")[:dimension]
        ds = Dataset()
        ds.create_ordered_zone(
            data={**dict(zip(names, nodes, strict=True)), "f": np.arange(nodes[0].size)}
        )
        ds.set_grid(*names)
        rest = [0.5] * (dimension - 1)
        for fe in (False, True):
            here = ds.to_fe() if fe else ds
            batch = _batch(here, [[x[1], *rest]], [[x[3], *rest]])
            assert batch.status.tolist() == ["end"]
            np.testing.assert_array_equal(batch.points[:, 0], x[1:4])
            (zone,) = here.slice_line([x[1], *rest], [x[3], *rest]).zones
            np.testing.assert_array_equal(np.unique(np.asarray(zone["x"])), x[1:4])

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_translated_wall(self, dtype: type) -> None:
        """Lines across a block far along x, and above it, as at the origin.

        A line 0.1 above the block misses it, though the rounding of x in single
        precision there is 0.06.
        """
        x, y = np.meshgrid(1e6 + np.linspace(0, 2, 5), [0.0, 1.0], indexing="ij")
        ds = Dataset()
        ds.create_ordered_zone(
            data={"x": x.astype(dtype), "y": y.astype(dtype), "f": np.ones(x.shape)}
        )
        ds.set_grid("x", "y")
        x0 = float(np.asarray(ds.zones[0]["x"])[0, 0])
        batch = _batch(
            ds, [[x0, 0.5], [x0, 1.1]], [[x0 + 2, 0.5], [x0 + 2, 1.1]], variables=["f"]
        )
        assert batch.status.tolist() == ["end", "outside"]
        np.testing.assert_array_equal(batch.points[:, 1], 0.5)
        np.testing.assert_allclose(batch.distance, np.linspace(0, 2, 5), atol=1e-9)
        np.testing.assert_array_equal(batch.values["f"], 1.0)

    @pytest.mark.parametrize("x0", [0.0, 1e6])
    @pytest.mark.parametrize("kind", ["ordered", "fe", "poly"])
    def test_translated_mesh(self, x0: float, kind: str) -> None:
        """Random lines through the warped cube far along x, as ``slice_line``."""
        ds = _mesh(kind, 3)
        for zone in ds.zones:
            zone["x"] = np.asarray(zone["x"]) + x0
        starts, ends = _random_lines(20, [0.1] * 3, [0.9] * 3)
        starts[:, 0] += x0
        ends[:, 0] += x0
        batch = _batch(ds, starts, ends, variables=["f"])
        assert (batch.status == "end").all()
        for k in range(len(batch)):
            reference = _reference(ds, starts[k], ends[k], ("f",), atol=1e-9)
            assert reference is not None
            # within the rounding of x, 1.2e-10 at 1e6: slice_line cuts the cells
            # where they are, and its points are a few of those off, up to 14 in
            # 200 random lines
            np.testing.assert_allclose(
                batch.points[batch.line(k)],
                reference[0],
                rtol=0,
                atol=32 * np.spacing(x0 + 1.0),
            )

    @pytest.mark.parametrize("fe", [False, True])
    def test_boundary_layer(self, fe: bool) -> None:
        """Wall-normal lines through cells from 1e-8 high, as ``slice_line``."""
        spacing = 1e-8 * 1.6 ** np.arange(30)
        wall = np.r_[0.0, np.cumsum(spacing)]
        i, j, k = np.meshgrid(
            np.linspace(0, 1, 5), wall, np.linspace(0, 1, 3), indexing="ij"
        )
        x, y, z = i + 0.02 * k, j, k
        ds = Dataset()
        ds.create_ordered_zone(data={"x": x, "y": y, "z": z, "f": _linear(x, y, z)})
        ds.set_grid("x", "y", "z")
        ds = ds.to_fe() if fe else ds
        rng = np.random.default_rng(6)
        starts = np.column_stack([
            rng.uniform(0.1, 0.9, 10),
            np.zeros(10),
            rng.uniform(0.1, 0.9, 10),
        ])
        ends = starts + [0.0, 0.01, 0.0]
        batch = _batch(ds, starts, ends, variables=["f"])
        assert (batch.status == "end").all()
        for k in range(len(batch)):
            points = batch.points[batch.line(k)]
            np.testing.assert_allclose(points[1:-1, 1], wall[1 : len(points) - 1])
            reference = _reference(ds, starts[k], ends[k], ("f",))
            assert reference is not None
            np.testing.assert_allclose(points, reference[0], rtol=0, atol=1e-15)
            np.testing.assert_allclose(
                batch.values["f"][batch.line(k)], _linear(*points.T), atol=1e-12
            )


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

    def test_to_dataset_distance_name(self) -> None:
        """The distance takes another name, not that of a variable of the lines."""
        ds = _mesh("ordered", 2)
        ds.zones[0]["distance"] = np.asarray(ds.zones[0]["f"]) * 0 + 7.0
        batch = _batch(ds, [[0.1, 0.2]], [[0.9, 0.7]])
        with pytest.raises(ValueError, match="pick another distance="):
            batch.to_dataset()
        out = batch.to_dataset(distance="s")
        np.testing.assert_array_equal(np.asarray(out.zones[0]["s"]), batch.distance)
        np.testing.assert_array_equal(np.asarray(out.zones[0]["distance"]), 7.0)
        with pytest.raises(ValueError, match="pick another distance="):
            batch.to_dataset(distance="x")
        # A variable the lines do not take is no clash
        few = _batch(ds, [[0.1, 0.2]], [[0.9, 0.7]], variables=["f"])
        assert few.to_dataset().variable_names == ["x", "y", "f", "distance"]

    def test_to_dataset_empty(self) -> None:
        """A batch of lines all outside gives the variables and no zone."""
        ds = _mesh("ordered", 2)
        out = _batch(ds, [[5.0, 5.0]], [[6.0, 6.0]]).to_dataset()
        assert len(out.zones) == 0
        assert out.variable_names == ["x", "y", "f", "c", "distance"]
        assert out.grid == ("x", "y")

    def test_to_dataset_metadata(self) -> None:
        """Units, the grid's axes and the reference state come with the lines."""
        ds = Dataset()
        x, z = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 3), indexing="ij")
        ds.create_ordered_zone(data={"x": x, "z": z, "p": 100.0 + x})
        ds.set_grid(x="x", z="z")
        ds.units.update({"x": "m", "p": "Pa"})
        ds.set_reference_variable(pressure="p")
        ds.set_reference_constant(pressure=100.0)
        ds.normalize(["p"])
        batch = _batch(ds, [[0.1, 0.2]], [[0.9, 0.7]])
        out = batch.to_dataset()
        assert out.grid == ("x", "z")
        assert out._grid_axes() == (0, 2)
        assert dict(out.units) == {"x": "m", "p": "Pa"}
        p = np.asarray(out.zones[0]["p"]).copy()
        np.testing.assert_allclose(p, 1.0 + batch.points[:, 0] / 100.0)
        assert out.denormalize() == ["p"]
        np.testing.assert_allclose(out.zones[0]["p"], 100.0 * p)

    def test_passive(self) -> None:
        """A variable passive in every zone a line crosses is passive in its zone.

        Demonstrates:
        - ``q`` passive in both blocks: passive in every line's zone, NaN in values
        - ``h`` with data in the second block only: passive on a line in the
          first, NaN where a line crossing both is in the first, as ``slice_line``
        """
        ds = Dataset()
        for x0 in (0.0, 1.0):
            x, y = np.meshgrid(
                np.linspace(x0, x0 + 1, 3), np.linspace(0, 1, 3), indexing="ij"
            )
            data = {"x": x, "y": y, "f": x + y}
            if x0:
                data["h"] = 2 * x
            ds.create_ordered_zone(data=data)
        ds.add_variable("q")
        ds.set_grid("x", "y")
        batch = _batch(ds, [[0.2, 0.5], [0.2, 0.3]], [[0.8, 0.5], [1.8, 0.3]])
        assert np.isnan(batch.values["q"]).all()
        out = batch.to_dataset()
        first, both = out.zones
        assert first.variables["q"].is_passive() and both.variables["q"].is_passive()
        assert first.variables["h"].is_passive()
        assert not both.variables["h"].is_passive()
        reference = ds.slice_line([0.2, 0.5], [0.8, 0.5]).zones[0]
        assert reference.variables["h"].is_passive()
        h = np.asarray(both["h"])
        x = np.asarray(both["x"])
        assert np.isnan(h[x < 1]).all()
        np.testing.assert_allclose(h[x > 1], 2 * x[x > 1])

    @pytest.mark.parametrize("fe", [False, True])
    def test_passive_at_interface(self, fe: bool) -> None:
        """The point between a block without a variable and one with it has it.

        Demonstrates:
        - ``p`` passive in the first block and x + 10 in the second: 11 at x = 1,
          either way, as ``slice_line`` takes the first finite value there
        """
        ds = Dataset()
        for x0 in (0.0, 1.0):
            x, y = np.meshgrid(
                np.linspace(x0, x0 + 1, 3), np.linspace(0, 1, 3), indexing="ij"
            )
            data = {"x": x, "y": y}
            if x0:
                data["p"] = x + 10
            ds.create_ordered_zone(data=data)
        ds.set_grid("x", "y")
        if fe:
            ds = ds.to_fe()
        batch = _batch(ds, [[0.2, 0.5], [1.8, 0.5]], [[1.8, 0.5], [0.2, 0.5]])
        for k in range(2):
            x = batch.points[batch.line(k)][:, 0]
            p = batch.values["p"][batch.line(k)]
            np.testing.assert_allclose(p[x >= 1], x[x >= 1] + 10)
            assert np.isnan(p[x < 1]).all()
            assert 1.0 in x
        reference = ds.slice_line([0.2, 0.5], [1.8, 0.5], group="all").zones[0]
        x = np.asarray(reference["x"])
        assert np.asarray(reference["p"])[x == 1.0] == pytest.approx(11.0)

    def test_normalized_in_one_zone(self) -> None:
        """A variable normalized in one zone and not the next is an error."""
        ds = Dataset()
        for x0 in (0.0, 1.0):
            x, y = np.meshgrid(
                np.linspace(x0, x0 + 1, 3), np.linspace(0, 1, 3), indexing="ij"
            )
            ds.create_ordered_zone(data={"x": x, "y": y, "p": 100.0 + 0 * x})
        ds.set_grid("x", "y")
        ds.select(zones=[0]).normalize(["p"], by=100.0, inplace=True)
        with pytest.raises(ValueError, match="normalized in some zones"):
            next(ds.slice_lines([[0.2, 0.5]], [[1.8, 0.5]]))
        batch = _batch(ds, [[0.2, 0.5]], [[1.8, 0.5]], variables=[])
        assert batch.status.tolist() == ["end"]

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
    """The cells of a grid are made once a call, and go with its batches."""

    def test_made_once_a_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Zones of one grid share cells; extend uses them, a new call makes them."""
        from tecio import _lines

        made = []
        mesh = _lines.Mesh
        monkeypatch.setattr(_lines, "Mesh", lambda *a: made.append(1) or mesh(*a))
        ds = _mesh("fe", 3)
        ds.create_fe_zone(
            zone_type=ds.zones[0].zone_type,
            data={"f": np.asarray(ds.zones[0]["f"]) + 1, "c": ds.zones[0]["c"]},
            node_map=ds.zones[0].node_map,
            locations={"c": "cell"},
        )
        ds.zones[1].share_variables(["x", "y", "z"], ds.zones[0])
        ds.zones[1].share_connectivity(ds.zones[0])
        starts, ends = _random_lines(5, [0.1] * 3, [0.9] * 3)
        middle = (starts + ends) / 2
        first = _batch(ds, starts, middle)
        assert len(made) == 1
        first.extend(ends)
        assert len(made) == 1
        _batch(ds, starts, ends)
        assert len(made) == 2

    @pytest.mark.parametrize("fe", [False, True])
    def test_moved_in_place(self, fe: bool) -> None:
        """Coordinates changed in place between calls move the lines' cells."""
        ds = _mesh("fe" if fe else "ordered", 2)
        starts, ends = _random_lines(5, [0.1] * 2, [0.9] * 2)
        before = _batch(ds, starts, ends)
        x = ds.zones[0]._vars[0]._values
        x += 10.0
        after = _batch(ds, starts + [10.0, 0.0], ends + [10.0, 0.0])
        assert (after.status == "end").all()
        np.testing.assert_allclose(after.points, before.points + [10.0, 0.0])

    def test_released(self) -> None:
        """The cells hold no arrays once the batches are gone.

        Demonstrates:
        - The dataset's arrays go with it
        - Coordinates replaced between calls go when the batches are gone
        """
        ds = _mesh("fe", 3)
        batch = _batch(ds, *_random_lines(5, [0.1] * 3, [0.9] * 3))
        old = weakref.ref(ds.zones[0]._vars[0]._values)
        for _ in range(3):
            ds.zones[0]["x"] = np.asarray(ds.zones[0]["x"]) + 0.0
            _batch(ds, *_random_lines(5, [0.1] * 3, [0.9] * 3))
        assert old() is not None  # the batch still holds its cells
        del batch
        gc.collect()
        assert old() is None
        grid = weakref.ref(ds.zones[0]._vars[0]._values)
        _batch(ds, *_random_lines(5, [0.1] * 3, [0.9] * 3))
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
