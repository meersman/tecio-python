"""Lifetime of the arrays a dataset holds: who keeps them alive, and when they go.

Each test makes **fresh** inputs inside a helper, runs the operation and returns only
weak references to the stored arrays. Once the helper returns, garbage collection must
free every array that nothing else owns. A weak reference to the short-lived wrapper
``zone["x"]`` would not prove this, so the references are taken to the arrays the
variables store. Only the helpers here read that private storage.

Sharing is checked with :func:`numpy.shares_memory`, never by comparing values.
"""

from __future__ import annotations

import dataclasses
import gc
import weakref
from collections.abc import Callable

import numpy as np
import pytest

from tecio import Dataset

# ======================================================================================
# Helpers: the only code that reads the private storage of variables
# ======================================================================================


def _block() -> Dataset:
    """The asymmetric box 0≤x≤4, 0≤y≤3, 0≤z≤2 with q = x + 2y + 3z (integral 192)."""
    x, y, z = np.indices((5, 4, 3), dtype=float)
    ds = Dataset()
    ds.create_ordered_zone(
        data={"x": x.copy(), "y": y.copy(), "z": z.copy(), "q": x + 2 * y + 3 * z}
    )
    ds.set_grid("x", "y", "z")
    return ds


def _transient(steps: int = 3) -> Dataset:
    """Surfaces of one strand, every step sharing the grid of the first."""
    x, y = np.indices((5, 4), dtype=float)
    ds = Dataset()
    first = ds.create_ordered_zone(
        title="t0",
        data={"x": x.copy(), "y": y.copy(), "q": x + 2 * y},
        solution_time=0.0,
        strand_id=1,
    )
    for step in range(1, steps):
        ds.create_ordered_zone(
            title=f"t{step}",
            data={
                "x": first.variables["x"],
                "y": first.variables["y"],
                "q": (step + 1) * (x + 2 * y),
            },
            solution_time=float(step),
            strand_id=1,
        )
    ds.set_grid("x", "y")
    return ds


def _arrays_in(value: object, seen: dict[int, np.ndarray]) -> None:
    """Add every array held by *value*: itself, its items, or its dataclass fields."""
    if isinstance(value, np.ndarray):
        seen.setdefault(id(value), value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _arrays_in(item, seen)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            _arrays_in(getattr(value, field.name), seen)


def _stored(ds: Dataset) -> list[np.ndarray]:
    """Return every array *ds* stores, each once.

    The values of the variables, and the connectivity: node maps of classic and
    mixed zones, polyhedral face arrays, boundary connections, face neighbors and
    any cached frames, whatever the zone holds in its connectivity record.
    """
    seen: dict[int, np.ndarray] = {}
    for zone in ds.zones:
        for var in zone._vars:
            if var._values is not None:
                seen.setdefault(id(var._values), var._values)
        _arrays_in(zone._conn, seen)
    return list(seen.values())


def _refs(ds: Dataset) -> list[weakref.ref]:
    """Weak references to the arrays of *ds*, and to the arrays they are views of."""
    refs = []
    for array in _stored(ds):
        refs.append(weakref.ref(array))
        base = array.base
        while isinstance(base, np.ndarray):
            refs.append(weakref.ref(base))
            base = base.base
    return refs


def _alive(refs: list[weakref.ref]) -> list[int]:
    """Collect garbage and return the positions of the references still alive."""
    gc.collect()
    return [i for i, ref in enumerate(refs) if ref() is not None]


# ======================================================================================
# Each operation releases its source and its result
# ======================================================================================


def _iterate_one_batch(ds: Dataset) -> None:
    """Abandon a line iterator after its first batch."""
    stream = ds.slice_lines([[0.1, 0.2, 0.3]] * 2, [[3.2, 0.2, 0.3]] * 2, batch=1)
    batch = next(stream)
    assert batch.status[0] == "end"


def _exhaust_batches(ds: Dataset) -> None:
    """Read every batch of a line iterator."""
    stream = ds.slice_lines([[0.1, 0.2, 0.3]] * 3, [[3.2, 0.2, 0.3]] * 3, batch=2)
    assert sum(len(batch.status) for batch in stream) == 3


def _close_batches(ds: Dataset) -> None:
    """Close a line iterator before it is exhausted."""
    stream = ds.slice_lines([[0.1, 0.2, 0.3]] * 3, [[3.2, 0.2, 0.3]] * 3, batch=1)
    next(stream)
    stream.close()


def _overwrite_gradient(ds: Dataset) -> Dataset:
    ds.gradient("q")
    ds.gradient("q", overwrite=True)
    return ds


def _merged(ds: Dataset) -> Dataset:
    out = Dataset()
    out.merge(ds)
    out.merge(_block(), merge_grids=True)
    return out


def _to_fe_to_ordered(ds: Dataset, refs: list[weakref.ref]) -> Dataset:
    """The intermediate FE dataset's node map is in neither source nor result."""
    fe = ds.to_fe()
    refs.extend(_refs(fe))
    return fe.to_ordered()


def _poly(ds: Dataset) -> Dataset:
    """A polyhedral copy, for face arrays: one brick per cell of a small block."""
    out = Dataset()
    fe = ds.isel(i=slice(0, 2), j=slice(0, 2), k=slice(0, 2)).to_fe()
    out.merge(fe)
    zone = out.zones[0]
    nodes = np.asarray(zone.node_map)[0]
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    poly = Dataset()
    poly.create_poly_zone(
        zone_type="FEPOLYHEDRON",
        face_nodes=np.concatenate([nodes[f] for f in faces]),
        face_node_counts=np.full(6, 4),
        face_left_elements=np.zeros(6, dtype=np.int32),
        face_right_elements=np.full(6, -1, dtype=np.int32),
        data={name: np.asarray(zone[name]).copy() for name in ("x", "y", "z", "q")},
    )
    poly.set_grid("x", "y", "z")
    # Zero-based cells, -1 where no cell is behind a face: one closed unit brick
    assert poly.zones[0].num_elements == 1
    np.testing.assert_allclose(np.asarray(poly.zones[0].cell_measures()), [1.0])
    return poly


#: Operations that return a dataset, by name; each may add references of its own.
_RESULTS: dict[str, Callable[[Dataset, list[weakref.ref]], Dataset]] = {
    "select": lambda ds, _: ds.select(),
    "copy": lambda ds, _: ds.copy(),
    "deep copy": lambda ds, _: ds.select().copy(deep=True),
    "isel": lambda ds, _: ds.isel(i=slice(1, 3)),
    "deep isel": lambda ds, _: ds.isel(i=slice(1, 3), deep=True),
    "where": lambda ds, _: ds.where(lambda zone: zone["x"] > 1, drop=True),
    "merge": lambda ds, _: _merged(ds),
    "to_fe": lambda ds, _: ds.to_fe(),
    "to_fe to_ordered": _to_fe_to_ordered,
    "slice": lambda ds, _: ds.slice(x=1.125),
    "isosurface": lambda ds, _: ds.isosurface("q", 4.125),
    "probe": lambda ds, _: ds.probe([[0.1, 0.2, 0.3]]),
    "gradient overwrite": lambda ds, _: _overwrite_gradient(ds),
    "polyhedra": lambda ds, _: _poly(ds),
}

#: Operations whose result is not a dataset; they must leave nothing behind.
_SIDE: dict[str, Callable[[Dataset], object]] = {
    "integrate": lambda ds: ds.integrate("q", zones=[0]),
    "average": lambda ds: ds.average("q", zones=[0]),
    "one batch": _iterate_one_batch,
    "all batches": _exhaust_batches,
    "closed batches": _close_batches,
}


def _run_and_drop(operation: str) -> list[weakref.ref]:
    """Run *operation* on a fresh box; return weak references to every array touched."""
    ds = _block()
    refs = _refs(ds)
    if operation in _SIDE:
        _SIDE[operation](ds)
        return refs
    out = _RESULTS[operation](ds, refs)
    assert out.zones
    refs.extend(_refs(out))
    return refs


@pytest.mark.parametrize("operation", [*_RESULTS, *_SIDE])
def test_arrays_released(operation: str) -> None:
    """Every array of the source and the result goes once the last owner goes."""
    refs = _run_and_drop(operation)
    assert len(refs) >= 4
    assert _alive(refs) == []


def test_released_after_invalid_input() -> None:
    """An operation that raises keeps nothing alive either."""

    def run() -> list[weakref.ref]:
        ds = _block()
        refs = _refs(ds)
        with pytest.raises((KeyError, ValueError)):
            next(ds.slice_lines([[0.1, 0.2]], [[3.2, 0.2, 0.3]]))
        with pytest.raises((KeyError, ValueError)):
            next(ds.slice_lines([[0.1, 0.2, 0.3]], [[3.2, 0.2, 0.3]], variables=["no"]))
        with pytest.raises((KeyError, ValueError)):
            ds.gradient("nope")
        return refs

    assert _alive(run()) == []


# ======================================================================================
# What must stay alive
# ======================================================================================


def test_shallow_selection_has_a_live_owner() -> None:
    """A selection keeps the arrays it references; a deep copy does not."""

    def run() -> tuple[weakref.ref, Dataset, Dataset]:
        ds = _block()
        original = weakref.ref(ds.zones[0]._vars[0]._values)
        return original, ds.select(), ds.copy(deep=True)

    original, selected, independent = run()
    assert _alive([original]) == [0]
    assert not np.shares_memory(selected.zones[0]["x"], independent.zones[0]["x"])
    del selected
    assert _alive([original]) == []
    assert independent.integrate("q", zones=[0]) == pytest.approx(192.0)


def test_basic_slice_keeps_its_base() -> None:
    """``isel`` returns views that keep the source arrays; ``deep=True`` does not."""

    def run(deep: bool) -> tuple[list[weakref.ref], Dataset]:
        ds = _block()
        return _refs(ds), ds.isel(i=slice(1, 3), deep=deep)

    refs, view = run(deep=False)
    assert np.shares_memory(view.zones[0]["x"], view.zones[0]._vars[0]._values)
    assert _alive(refs) == list(range(len(refs)))
    view_refs = _refs(view)
    del view
    assert _alive(refs + view_refs) == []

    refs, copy = run(deep=True)
    assert _alive(refs) == []
    np.testing.assert_array_equal(copy.zones[0]["x"][:, 0, 0], [1.0, 2.0])


def test_deep_copy_keeps_its_own_sharing() -> None:
    """A deep copy shares within itself as the source did, and nothing with it."""

    def run() -> tuple[list[weakref.ref], Dataset]:
        ds = _transient()
        return _refs(ds), ds.copy(deep=True)

    refs, copy = run()
    assert _alive(refs) == []
    first = copy.zones[0]
    for zone in copy.zones[1:]:
        assert zone.variables["x"].is_shared()
        assert np.shares_memory(zone["x"], first["x"])
        assert not np.shares_memory(zone["q"], first["q"])
    np.testing.assert_array_equal(copy.zones[2]["q"], 3 * np.asarray(first["q"]))


def test_shared_grid_outlives_its_first_owner() -> None:
    """A grid shared over time lives while any zone holds it, and goes after the last.

    The zone that first held the grid is deleted, a subset is selected and a field is
    edited; the sharing, the strand and the grid survive each step.
    """

    def run() -> tuple[weakref.ref, Dataset]:
        ds = _transient(4)
        grid = weakref.ref(ds.zones[0]._vars[0]._values)
        ds.delete_zones(0)
        subset = ds.select(zones=[0, 2])
        subset.zones[1]["q"] = np.asarray(subset.zones[1]["q"]) * 0.0
        return grid, subset

    grid, subset = run()
    assert _alive([grid]) == [0]
    assert [zone.title for zone in subset.zones] == ["t1", "t3"]
    assert np.shares_memory(subset.zones[0]["x"], subset.zones[1]["x"])
    assert [zone.strand_id for zone in subset.zones] == [1, 1]
    assert [zone.solution_time for zone in subset.zones] == [1.0, 3.0]
    assert subset.grid == ("x", "y")
    np.testing.assert_array_equal(subset.zones[1]["q"], 0.0)
    assert np.asarray(subset.zones[0]["q"]).max() == 2 * (4 + 2 * 3)
    del subset
    assert _alive([grid]) == []


def test_batch_holds_the_grid_it_searched() -> None:
    """A line batch keeps the grid it was cut from until the batch goes.

    The grid is replaced while the batch is alive: the old one must outlive the
    replacement and go with the batch, and a new search must use the new grid.
    """
    ds = _block()
    old = weakref.ref(ds.zones[0]._vars[0]._values)
    batch = next(ds.slice_lines([[0.1, 0.2, 0.3]], [[3.2, 0.2, 0.3]], batch=1))
    ds.zones[0]["x"] = np.asarray(ds.zones[0]["x"]) + 10.0
    assert _alive([old]) == [0]
    del batch
    assert _alive([old]) == []
    moved = next(ds.slice_lines([[10.1, 0.2, 0.3]], [[13.2, 0.2, 0.3]], batch=1))
    assert moved.status[0] == "end"
    np.testing.assert_allclose(
        moved.points[[0, -1]], [[10.1, 0.2, 0.3], [13.2, 0.2, 0.3]]
    )
