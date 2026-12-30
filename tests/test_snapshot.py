"""The dataset snapshot of the atomicity tests detects every change it must.

:func:`helpers.snapshot_dataset` is the oracle of the failed-operation tests: a
rejected operation must leave its snapshot unchanged. Each case here changes one
thing a failed operation must preserve and checks the comparison fails; a snapshot
that misses it would let a partial change pass.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from helpers import assert_same_snapshot, snapshot_dataset

from tecio import Dataset, SharingWarning


def _dataset() -> Dataset:
    """Two ordered surfaces sharing their grid, and a quadrilateral surface, in 3-D."""
    x, y = np.indices((4, 3), dtype=float)
    z = np.zeros_like(x)
    ds = Dataset(title="snapshot")
    a = ds.create_ordered_zone(
        title="a",
        data={"x": x.copy(), "y": y.copy(), "z": z, "q": x + 2 * y},
        solution_time=0.0,
        strand_id=1,
    )
    ds.create_ordered_zone(
        title="b",
        data={
            "x": a.variables["x"],
            "y": a.variables["y"],
            "z": a.variables["z"],
            "q": 2 * (x + 2 * y),
        },
        solution_time=1.0,
        strand_id=1,
    )
    ds.create_fe_zone(
        title="c",
        zone_type="FEQUADRILATERAL",
        node_map=np.array([[0, 1, 2, 3], [1, 4, 5, 2]]),
        data={
            "x": np.array([0.0, 1, 1, 0, 2, 2]),
            "y": np.array([0.0, 0, 1, 1, 0, 1]),
            "z": np.zeros(6),
            "q": np.arange(6.0),
        },
    )
    ds.set_grid("x", "y", "z")
    ds.auxdata["note"] = "kept"
    return ds


def _stored(ds: Dataset, zone: int, name: str) -> np.ndarray:
    return ds.zones[zone].variables[name]._values


def _unshare(ds: Dataset) -> None:
    """Give zone b its own copy of x: equal values, sharing gone."""
    with pytest.warns(SharingWarning):
        ds.zones[1].variables["x"].set_values(np.array(ds.zones[0]["x"], copy=True))


def _reverse_first_cell(ds: Dataset) -> None:
    node_map = ds.zones[2]._conn.node_map
    node_map[0] = node_map[0, ::-1].copy()


#: One change each that a failed operation must not leave behind.
CHANGES: dict[str, Callable[[Dataset], object]] = {
    "file type": lambda ds: setattr(ds, "file_type", "SOLUTION"),
    "zone boundary condition": lambda ds: ds.zones[2].set_reference_property(
        boundary_condition="Wall"
    ),
    "zone is boundary": lambda ds: ds.zones[2].set_reference_property(is_boundary=True),
    "reference constant": lambda ds: ds.set_reference_constant(mach_number=0.5),
    "reference variable": lambda ds: ds.set_reference_variable(pressure="q"),
    "title": lambda ds: setattr(ds, "title", "other"),
    "zone title": lambda ds: setattr(ds.zones[1], "title", "other"),
    "solution time": lambda ds: setattr(ds.zones[1], "solution_time", 2.0),
    "strand": lambda ds: setattr(ds.zones[1], "strand_id", 2),
    "dataset aux": lambda ds: ds.auxdata.__setitem__("note", "changed"),
    "zone aux": lambda ds: ds.zones[0].auxdata.__setitem__("note", "added"),
    "value in place": lambda ds: _stored(ds, 0, "q").flat.__setitem__(5, 99.0),
    "NaN": lambda ds: _stored(ds, 2, "q").__setitem__(1, np.nan),
    "node map in place": _reverse_first_cell,
    "sharing": _unshare,
    "grid": lambda ds: ds.set_grid("y", "x", "z"),
}


def test_unchanged_dataset_matches() -> None:
    """The control: a snapshot matches itself and an untouched dataset."""
    ds = _dataset()
    before = snapshot_dataset(ds)
    assert_same_snapshot(before, snapshot_dataset(ds))


@pytest.mark.parametrize("change", list(CHANGES))
def test_change_detected(change: str) -> None:
    ds = _dataset()
    before = snapshot_dataset(ds)
    CHANGES[change](ds)
    with pytest.raises(AssertionError):
        assert_same_snapshot(before, snapshot_dataset(ds))
