#!/usr/bin/env python3
"""pytest tests for plotting datasets and zones with matplotlib.

Each test builds a small dataset, plots it, and checks the matplotlib objects, so
it doubles as a reference:

* ``ds.plot()`` and ``tecio.plot(ds)``: the grid gives the axes, labels and units
  the axis labels, zone labels the legend.
* ``ds.plot.line``: x and y, several y, legends, extending an axes, a second y
  axis, subplots, sorting, grouping, blanking.
* Which zones show: boundaries, solution times, strands, given zones.
* Backends other than matplotlib.

Run directly:

    $ python tests/test_plotting.py -v
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt  # noqa: E402

import tecio  # noqa: E402
from tecio import Dataset, Zone, var  # noqa: E402
from tecio.plotting import register_backend, set_backend  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """Close the figures a test made."""
    yield
    plt.close("all")


def _waves() -> Dataset:
    """Return two I-ordered zones of ``x`` and ``y``, sine and cosine.

    Returns:
        The dataset.
    """
    x = np.linspace(0, 2 * np.pi, 21)
    ds = Dataset()
    ds.create_ordered_zone(title="sin", data={"x": x, "y": np.sin(x)})
    ds.create_ordered_zone(title="cos", data={"x": x, "y": np.cos(x)})
    return ds


def _table() -> Dataset:
    """Return two zones of operating points, stored out of order.

    Three speed lines ``N`` of four back pressures ``pb`` each, shuffled.

    Returns:
        The dataset.
    """
    speed = np.repeat([0.8, 0.9, 1.0], 4)
    back = np.tile([1.0, 1.5, 2.0, 2.5], 3)
    order = np.random.default_rng(0).permutation(12)
    ds = Dataset()
    for title, scale in (("nosetip", 1.0), ("frustum", 1.1)):
        ds.create_ordered_zone(
            title=title,
            data={
                "mdot": (10 * speed - back)[order],
                "OPR": (scale * 3 * speed * back)[order],
                "TPR": (scale * 2 * speed * back)[order],
                "pb": back[order],
                "N": speed[order],
            },
        )
    return ds


def _legend(ax) -> list[str]:
    legend = ax.get_legend()
    return [] if legend is None else [text.get_text() for text in legend.get_texts()]


# ======================================================================================
# Defaults
# ======================================================================================


class TestDefaults:
    """What the dataset knows sets up the plot."""

    def test_waves(self) -> None:
        """Two curves against the grid, with a legend of the zone titles.

        Demonstrates:
        - ``x`` and ``y`` are guessed as the grid, a curve per line zone
        - ``tecio.plot(ds)`` is ``ds.plot()``, returning matplotlib Axes
        - A guessed grid does not make the axes equal, one that is set does
        """
        ds = _waves()
        ax = ds.plot()
        assert isinstance(ax, plt.Axes)
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
        assert _legend(ax) == ["sin", "cos"]
        assert len(ax.get_lines()) == 2 and ax.get_aspect() == "auto"
        np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), ds.zones[0]["y"])

        assert _legend(tecio.plot(ds)) == ["sin", "cos"]
        ds.set_grid(x="x", y="y")
        assert ds.plot().get_aspect() == 1.0

    def test_labels_and_units(self) -> None:
        """Axis labels are the labels with units, legend entries the zone labels.

        Demonstrates:
        - Units already in a label or name are not added twice
        - Without a label the name is used, a zone without a label its title
        - The dataset title is the axes title
        """
        ds = _waves()
        ds.title = "Waves"
        ds.rename_variable("x", "x [m]")
        ds.units.update({"x [m]": "m", "y": "V"})
        ds.labels["y"] = "$V_{out}$"
        ds.zones[0].label = "Sine"
        ax = ds.plot()
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("x [m]", "$V_{out}$ [V]")
        assert _legend(ax) == ["Sine", "cos"] and ax.get_title() == "Waves"

    def test_one_zone(self) -> None:
        """A zone plots alone, with or without a dataset.

        Demonstrates:
        - ``zone.plot`` uses the labels of its dataset
        - A single line has no legend
        """
        ds = _waves()
        ds.labels["y"] = "signal"
        ax = ds.zones["cos"].plot()
        assert ax.get_ylabel() == "signal" and ax.get_legend() is None
        alone = Zone("t", data={"t": np.arange(4.0), "v": np.ones(4)})
        assert alone.plot().get_xlabel() == "t"

    def test_one_grid_variable(self) -> None:
        """With a grid of one variable, ``ds.plot(name)`` plots it against x.

        Demonstrates:
        - Without *y*, the variable after *x* is plotted
        """
        ds = _waves()
        ds.add_variable("p", 1.0)
        ds.set_grid(x="x")
        assert ds.plot().get_ylabel() == "y"
        assert ds.plot("p").get_ylabel() == "p"


# ======================================================================================
# Line plots
# ======================================================================================


class TestLine:
    """``ds.plot.line`` for tabular data."""

    def test_legend_entries(self) -> None:
        """Entries name what tells the lines apart.

        Demonstrates:
        - Several zones, one y: the zone
        - One zone, several y: the variable, the y labels joined on the axis
        - Several of both: ``"zone, variable"``
        """
        ds = _table()
        ds.labels.update({
            "OPR": "overall pressure ratio",
            "TPR": "total pressure ratio",
        })
        ax = ds.plot.line(x="mdot", y="OPR")
        assert _legend(ax) == ["nosetip", "frustum"]
        ax = ds.plot.line(x="mdot", y=["OPR", "TPR"], zones=["nosetip"])
        assert _legend(ax) == ["overall pressure ratio", "total pressure ratio"]
        assert ax.get_ylabel() == "overall pressure ratio, total pressure ratio"
        ax = ds.plot.line(x="mdot", y=["OPR", "TPR"])
        assert _legend(ax) == [
            "nosetip, overall pressure ratio",
            "nosetip, total pressure ratio",
            "frustum, overall pressure ratio",
            "frustum, total pressure ratio",
        ]
        assert ds.plot.line(x="mdot", y="OPR", legend=False).get_legend() is None

    def test_extend_axes(self) -> None:
        """A second call adds to the axes and extends its labels.

        Demonstrates:
        - ``ax=`` draws into existing axes, the legend grows
        - The y label gets the new label appended, once
        - Keywords go to ``Axes.plot``
        """
        ds = _table()
        ax = ds.plot.line(x="mdot", y="OPR", zones=["nosetip"], color="k")
        ds.plot.line(x="mdot", y="TPR", zones=["nosetip"], ax=ax, linestyle="--")
        ds.plot.line(x="mdot", y="TPR", zones=["frustum"], ax=ax)
        assert ax.get_ylabel() == "OPR, TPR"
        ds.plot.line(x="mdot", y="pb", zones=[0], ax=ax)
        ds.plot.line(x="mdot", y="pb", zones=[0], ax=ax)
        assert ax.get_ylabel() == "OPR, TPR, pb"
        assert ax.get_lines()[0].get_color() == "k"
        assert ax.get_lines()[1].get_linestyle() == "--"
        assert len(_legend(ax)) == 5

    def test_label_names_one_line(self) -> None:
        """``label=`` names the line of a plot of one line, as in matplotlib.

        Demonstrates:
        - For several lines it raises, they are named by the dataset
        """
        ds = _waves()
        ax = ds.plot.line(zones=["sin"], label="measured")
        assert ax.get_lines()[0].get_label() == "measured"
        with pytest.raises(ValueError, match="names one line"):
            ds.plot.line(label="both")

    def test_secondary_axis_and_subplots(self) -> None:
        """A second y axis on the right, or one panel per y.

        Demonstrates:
        - Lines on the right axis take the next colors, one legend for both
        - ``subplots=True`` returns an array of Axes sharing x
        """
        ds = _table()
        ax = ds.plot.line(x="mdot", y=["OPR", "TPR"], secondary_y="TPR", zones=[0])
        right = [other for other in ax.figure.axes if other is not ax][0]
        assert (ax.get_ylabel(), right.get_ylabel()) == ("OPR", "TPR")
        assert ax.get_lines()[0].get_color() != right.get_lines()[0].get_color()
        assert _legend(ax) == ["OPR", "TPR"]
        ds.plot.line(x="mdot", y=["OPR", "TPR"], secondary_y="TPR", zones=[1], ax=ax)
        assert len(ax.figure.axes) == 2 and len(right.get_lines()) == 2
        colors = [line.get_color() for line in [*ax.get_lines(), *right.get_lines()]]
        assert len(set(colors)) == 4
        with pytest.raises(ValueError, match="not in y"):
            ds.plot.line(x="mdot", y="OPR", secondary_y="TPR")

        axes = ds.plot.line(x="mdot", y=["OPR", "TPR"], subplots=True)
        assert axes.shape == (2,)
        assert [a.get_ylabel() for a in axes] == ["OPR", "TPR"]
        assert axes[1].get_xlabel() == "mdot" and _legend(axes[0]) == [
            "nosetip",
            "frustum",
        ]

    def test_sort_and_group(self) -> None:
        """Points joined in the order of a variable, one line per group.

        Demonstrates:
        - ``sort_by`` joins the points of a cane curve by back pressure
        - ``group_by`` splits a zone into speed lines, ``"N = 0.9"``
        """
        ds = _table()
        ax = ds.plot.line(x="mdot", y="OPR", zones=[0], sort_by="pb")
        line = ax.get_lines()[0]
        assert len(line.get_xdata()) == 12
        ax = ds.plot.line(x="mdot", y="OPR", zones=[0], sort_by="pb", group_by="N")
        assert _legend(ax) == ["N = 0.8", "N = 0.9", "N = 1"]
        for line, speed in zip(ax.get_lines(), (0.8, 0.9, 1.0), strict=True):
            np.testing.assert_allclose(
                line.get_xdata(), 10 * speed - np.arange(1, 3, 0.5)
            )
        ax = ds.plot.line(x="mdot", y="OPR", sort_by="pb", group_by="N")
        assert _legend(ax)[:2] == ["nosetip, N = 0.8", "nosetip, N = 0.9"]

    def test_blank(self) -> None:
        """Blanked points break the line, the data is not changed.

        Demonstrates:
        - A criterion, or a function of the zone
        """
        ds = _waves()
        ax = ds.plot.line(zones=["sin"], blank=var("x") > np.pi + 0.01)
        y = ax.get_lines()[0].get_ydata()
        assert np.isnan(y).sum() == 10 and not np.isnan(ds.zones[0]["y"]).any()
        ax = ds.plot.line(zones=["sin"], blank=lambda z: z["x"] > 3)
        assert np.isnan(ax.get_lines()[0].get_xdata()).sum() == 11

    def test_blank_keeps_gaps_in_sorted_lines(self) -> None:
        """Blanked points stay where they are when the points are sorted.

        Demonstrates:
        - The sort and group keys are those of the data, not blanked, so the
          line breaks at the blanked points instead of moving them to its end
        """
        ds = _table()
        ax = ds.plot.line(
            x="mdot",
            y="OPR",
            zones=[0],
            sort_by="pb",
            group_by="N",
            blank=var("pb") == 1.5,
        )
        for line in ax.get_lines():
            np.testing.assert_array_equal(np.isnan(line.get_ydata()), [0, 1, 0, 0])

    def test_lines_in_3d(self) -> None:
        """A grid of three variables makes lines in 3-D, as of the Lorenz system.

        Demonstrates:
        - 3-D axes with the z label, equal scales for a grid that is set
        - Naming x and y gives a plot in 2-D of the same data
        - No second y axis or subplots in 3-D
        """
        t = np.linspace(0, 4 * np.pi, 50)
        ds = Dataset()
        ds.create_ordered_zone(
            title="helix", data={"x": np.cos(t), "y": np.sin(t), "z": t, "t": t}
        )
        ds.units["z"] = "m"
        ax = ds.plot()
        assert ax.name == "3d" and ax.get_zlabel() == "z [m]"
        np.testing.assert_allclose(ax.get_lines()[0].get_data_3d()[2], t)
        assert ds.plot.line(x="x", y="y").name == "rectilinear"
        with pytest.raises(ValueError, match="3-D axes"):
            ds.plot(ax=plt.figure().add_subplot())
        with pytest.raises(ValueError, match="second y axis"):
            ds.plot.line(secondary_y="y")
        ds.set_grid(x="x", y="y", z="z")
        assert ds.plot().get_aspect() == "equal"

    def test_line_segments(self) -> None:
        """A FELINESEG zone is drawn by its cells, broken between them.

        Demonstrates:
        - Each cell is a piece of one line, so the legend has one entry
        """
        ds = Dataset()
        ds.create_fe_zone(
            title="segs",
            zone_type="FELINESEG",
            data={"x": np.arange(4.0), "y": np.arange(4.0) ** 2},
            node_map=[[0, 1], [2, 3]],
        )
        ax = ds.plot()
        x = ax.get_lines()[0].get_xdata()
        np.testing.assert_array_equal(np.isnan(x), [0, 0, 1, 0, 0, 1])
        with pytest.raises(ValueError, match="not sorted or grouped"):
            ds.plot.line(sort_by="x")

    def test_mistakes(self) -> None:
        """Unknown variables, zones that are not lines, mixed locations.

        Demonstrates:
        - A surface zone given to a line plot raises, one not given is skipped
        """
        ds = _waves()
        with pytest.raises(ValueError, match="Unknown variables"):
            ds.plot.line(y="q")
        ds.create_ordered_zone(
            title="sheet", data={"x": np.zeros((3, 3)), "y": np.zeros((3, 3))}
        )
        assert len(ds.plot.line().get_lines()) == 2
        with pytest.raises(ValueError, match="not a line zone"):
            ds.plot.line(zones=["sheet"])
        ds.plot(zones=["sheet"])  # a mesh plot
        with pytest.raises(ValueError, match="Unknown kind"):
            ds.plot(kind="pie")
        zone = ds.zones["sin"]
        zone["c"] = zone["y"].as_cell_centered()
        with pytest.raises(ValueError, match="other location"):
            ds.plot.line(y="c", zones=["sin"])


# ======================================================================================
# Which zones show
# ======================================================================================


class TestLineBlanking:
    """Blanking and connectivity of line zones."""

    def test_cell_blank_breaks_the_line(self) -> None:
        """A hidden segment is not drawn though both its ends belong to shown ones.

        Demonstrates:
        - A nodal blank hides the segments at the node, and nodes of no shown
          segment
        """
        ds = Dataset()
        ds.create_ordered_zone(
            data={
                "x": np.arange(4.0),
                "y": np.arange(4.0) ** 2,
                "c": np.array([0.0, 1.0, 0.0]),
            },
            locations={"c": "cell_centered"},
        )
        line = ds.plot.line(blank=var("c") > 0).lines[0]
        np.testing.assert_array_equal(line.get_xdata(), [0, 1, np.nan, 2, 3])
        # NaN in the data next to a hidden cell: x and y still match
        ds.zones[0]["y"] = np.array([0.0, 1.0, np.nan, 9.0])
        line = ds.plot.line(blank=var("c") > 0).lines[0]
        assert len(line.get_xdata()) == len(line.get_ydata()) == 5
        # Node 1 hides both its cells, so node 0 is in no cell shown
        line = ds.plot.line(blank=var("x") == 1).lines[0]
        np.testing.assert_array_equal(line.get_xdata(), [np.nan, np.nan, 2, 3])

    def test_closed_loop(self) -> None:
        """A function blank keeps its location in a loop of as many nodes as cells.

        Demonstrates:
        - FE line zones drop the segments of hidden cells
        """
        n = 6
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ds = Dataset()
        ds.create_fe_zone(
            title="loop",
            zone_type="FELINESEG",
            data={"x": np.cos(t), "y": np.sin(t), "c": np.arange(float(n))},
            locations={"x": "nodal", "y": "nodal", "c": "cell_centered"},
            node_map=np.column_stack([np.arange(n), (np.arange(n) + 1) % n]),
        )
        line = ds.plot.line(blank=lambda z: z["c"] < 3).lines[0]
        segments = line.get_xdata().reshape(-1, 3)  # start, end, gap
        np.testing.assert_allclose(segments[:, 0], np.cos(t[3:]))

    def test_grouped_blank(self) -> None:
        """Grouped or sorted, a nodal blank hides the points it is true at.

        Demonstrates:
        - The order of storage does not join the points of a group
        - A cell-centered blank of a grouped nodal plot raises
        - A zone whose groups are all NaN is skipped
        """
        ds = Dataset()
        ds.create_ordered_zone(
            title="a",
            data={
                "x": np.arange(5.0),
                "y": np.arange(5.0) ** 2,
                "g": np.array([0.0, 1, 0, 1, 0]),
                "c": np.zeros(4),
            },
            locations={"c": "cell_centered"},
        )
        ax = ds.plot.line(x="x", y="y", group_by="g", blank=var("g") == 1)
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 2, 4])
        ax = ds.plot.line(x="x", y="y", sort_by="g", blank=var("g") == 1)
        assert np.isfinite(ax.lines[0].get_xdata()).sum() == 3
        with pytest.raises(ValueError, match="cell-centered"):
            ds.plot.line(x="x", y="y", group_by="g", blank=var("c") > 0)
        # One evaluation per zone: every curve is blanked alike
        calls = []

        def stateful(zone):
            calls.append(zone.title)
            return zone["g"] == (len(calls) % 2)

        ax = ds.plot.line(x="x", y=["y", "x"], group_by="g", blank=stateful)
        assert calls == ["a"]
        hidden = [np.isnan(line.get_ydata()) for line in ax.lines]
        np.testing.assert_array_equal(hidden[0], hidden[2])
        ds.create_ordered_zone(
            title="b",
            data={"x": np.arange(3.0), "y": np.arange(3.0), "g": np.full(3, np.nan)},
        )
        ax = ds.plot.line(x="x", y="y", group_by="g")
        assert len(ax.lines) == 2

    def test_femixed_bars(self) -> None:
        """A FEMIXED zone of bars is a line zone, drawn by its sections."""
        ds = Dataset()
        ds.create_femixed_zone(
            title="bars",
            data={"x": np.arange(3.0), "y": np.array([0.0, 1, 0])},
            cell_shapes=["BAR"],
            node_maps=[[[0, 1], [1, 2]]],
        )
        line = ds.plot().lines[0]
        np.testing.assert_array_equal(line.get_xdata(), [0, 1, np.nan, 1, 2, np.nan])

    def test_group_by_many(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Groups keep the order of their points, many of them warn."""
        from tecio.plotting import _prepare

        ds = _table()
        zone = ds.zones["nosetip"]
        monkeypatch.setattr(_prepare, "MANY_GROUPS", 1)
        with pytest.warns(UserWarning, match="3 lines, one per value"):
            ax = ds.plot.line("pb", "OPR", group_by="N", zones=["nosetip"])
        speeds = np.asarray(zone["N"])
        for line, speed in zip(ax.lines, (0.8, 0.9, 1.0), strict=True):
            np.testing.assert_array_equal(
                line.get_xdata(), np.asarray(zone["pb"])[speeds == speed]
            )

    def test_detached_zone_labels(self) -> None:
        """A zone outside a dataset labels the axes from its own metadata."""
        ds = _waves()
        ds.labels["y"] = "Pressure"
        ds.units["y"] = "Pa"
        zone = ds.zones[0].copy()
        assert zone.dataset is None
        assert zone.plot.line().get_ylabel() == "Pressure [Pa]"


class TestZones:
    """Boundaries, solution times, strands and given zones."""

    def test_boundaries(self) -> None:
        """Boundary zones other than walls are hidden unless given.

        Demonstrates:
        - ``Common.IsBoundaryZone`` and ``Common.BoundaryCondition``, as Tecplot
        - A predicate picks zones
        """
        ds = _waves()
        ds.zones["sin"].set_reference_property(boundary_condition="Inflow")
        assert _legend(ds.plot.line()) == []
        assert len(ds.plot.line().get_lines()) == 1
        ds.zones["sin"].set_reference_property(boundary_condition="Wall")
        assert len(ds.plot.line().get_lines()) == 2
        ax = ds.plot.line(zones=lambda z: z.title.startswith("s"))
        assert len(ax.get_lines()) == 1

    def test_solution_times(self) -> None:
        """The last time shows by default, static zones always.

        Demonstrates:
        - ``solution_time`` is ``"first"``, ``"last"`` or a time, matched exactly
        - ``strand_id`` picks strands, loop over ``ds.solution_times``
        """
        ds = Dataset()
        x = np.arange(3.0)
        ds.create_ordered_zone(title="static", data={"x": x, "y": x})
        for strand in (1, 2):
            for time in (0.5, 1.0):
                ds.create_ordered_zone(
                    title=f"s{strand} t{time}",
                    data={"x": x, "y": x * time + strand},
                    solution_time=time,
                    strand_id=strand,
                )
        assert _legend(ds.plot()) == ["static", "s1 t1.0", "s2 t1.0"]
        assert _legend(ds.plot(solution_time="first"))[1:] == ["s1 t0.5", "s2 t0.5"]
        assert _legend(ds.plot(solution_time=0.5, strand_id=2)) == ["static", "s2 t0.5"]
        with pytest.raises(ValueError, match="solution time 0.7"):
            ds.plot(solution_time=0.7)
        with pytest.raises(ValueError, match="no zone is transient"):
            _waves().plot(solution_time=1.0)
        for time in ds.solution_times:
            assert len(ds.plot(solution_time=time).get_lines()) == 3
        assert len(ds.plot.line(zones=[1, 2]).get_lines()) == 2

    def test_zone_keys(self) -> None:
        """A title names every zone of that title, as for ``select``.

        Demonstrates:
        - A NumPy integer is an index
        """
        ds = Dataset()
        x = np.arange(3.0)
        for time in (0.0, 1.0):
            ds.create_ordered_zone(
                title="wall",
                data={"x": x, "y": x + time},
                solution_time=time,
                strand_id=1,
            )
        assert len(ds.plot.line(zones="wall").get_lines()) == 2
        assert len(ds.plot.line(zones="wall", solution_time="last").get_lines()) == 1
        assert len(ds.plot.line(zones=np.int64(1)).get_lines()) == 1


def test_import_does_not_load_matplotlib() -> None:
    """``import tecio`` works without matplotlib, it is loaded to draw."""
    code = "import sys, tecio; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


# ======================================================================================
# Contour, mesh and surface plots
# ======================================================================================


def _annulus(n: int = 6, m: int = 9) -> Dataset:
    """Return a half annulus, ordered, with nodal ``p`` and cell-centered ``c``.

    Returns:
        The dataset, grid ``x`` and ``y`` set.
    """
    r, t = np.meshgrid(np.linspace(1, 2, n), np.linspace(0, np.pi, m), indexing="ij")
    ds = Dataset()
    zone = ds.create_ordered_zone(
        title="ring", data={"x": r * np.cos(t), "y": r * np.sin(t), "p": r * np.cos(t)}
    )
    zone["c"] = zone["p"].as_cell_centered()
    ds.set_grid(x="x", y="y")
    return ds


def _block(dims: tuple[int, int, int] = (4, 5, 3)) -> Dataset:
    """Return one ordered block in 3-D with nodal ``q``.

    Returns:
        The dataset, grid ``x``, ``y``, ``z`` set.
    """
    i, j, k = np.meshgrid(*(np.arange(float(n)) for n in dims), indexing="ij")
    ds = Dataset()
    ds.create_ordered_zone(title="block", data={"x": i, "y": j, "z": k, "q": i + j * k})
    ds.set_grid(x="x", y="y", z="z")
    return ds


def _artists(ax, kind: type) -> list:
    return [a for a in ax.get_children() if isinstance(a, kind)]


class TestFields:
    """``contour``, ``mesh`` and ``surface`` plots of surface and volume zones."""

    def test_auto(self) -> None:
        """``ds.plot`` picks the kind: mesh in 2-D, surface in 3-D, contour with a
        variable.

        Demonstrates:
        - A contour plot has one color bar labeled with the variable
        - The axes of a grid have equal scales
        """
        from matplotlib.collections import LineCollection
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        ds = _annulus()
        ds.units["p"] = "Pa"
        ax = ds.plot()
        assert _artists(ax, LineCollection) and len(ax.figure.axes) == 1
        ax = ds.plot("p")
        assert len(ax.figure.axes) == 2 and ax.figure.axes[1].get_ylabel() == "p [Pa]"
        assert ax.get_aspect() == 1.0
        assert _artists(_block().plot(), Poly3DCollection)
        with pytest.raises(ValueError, match="shows no variable"):
            ds.plot("p", kind="mesh")

    def test_own_3d_axes(self) -> None:
        """Empty 3-D axes of the caller's own fit the data, not the default box.

        Demonstrates:
        - A second plot on the same axes widens the limits to hold both
        """
        ds = _block()
        for zone in ds.zones:
            zone["x"] = np.asarray(zone["x"]) * 0.01 + 5.0
        ax = plt.figure().add_subplot(projection="3d")
        ds.plot(ax=ax)
        low, high = ax.get_xlim3d()
        assert 4.9 < low < 5.0 and 5.03 < high < 5.2
        assert ax.get_zlim3d()[1] < 2.5
        _block().plot(ax=ax)
        assert ax.get_xlim3d()[0] < 0.5 < 5.0 < ax.get_xlim3d()[1]

    def test_shared_colorbar(self) -> None:
        """``colorbar=axes`` puts one color bar beside several subplots.

        Demonstrates:
        - Plots with the same ``vmin`` and ``vmax`` share the bar of the last
        """
        ds = _annulus()
        fig, axes = plt.subplots(2, 1)
        for ax in axes:
            last = ax is axes[-1]
            ds.plot.contour(
                "p", ax=ax, vmin=0, vmax=1, colorbar=axes if last else False
            )
        assert len(fig.axes) == 3
        bar = fig.axes[2]
        top, bottom = (ax.get_position() for ax in axes)
        assert bar.get_position().x0 > max(top.x1, bottom.x1)
        assert bar.get_position().height > top.height  # spans both rows

    def test_shared_colors(self) -> None:
        """Plots with the same levels color a value alike, whatever else they show.

        Demonstrates:
        - Values past ``vmin`` and ``vmax`` in one plot only change the arrows of
          its color bar, not the colors of the values inside the limits
        """

        def plot(values: np.ndarray, ax: object) -> object:
            i, j = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
            ds = Dataset()
            ds.create_ordered_zone(data={"x": i, "y": j, "f": values})
            ds.set_grid("x", "y")
            ds.plot.contour("f", ax=ax, vmin=0.0, vmax=1.0, levels=4)
            return next(c for c in ax.collections if c.norm is not None)

        inside = np.full((4, 3), 0.25)
        inside[0, 0], inside[-1, -1] = 0.0, 1.0
        outside = inside.copy()
        outside[0, 0], outside[-1, -1] = -1.0, 2.0
        fig, (left, right) = plt.subplots(1, 2)
        a, b = plot(inside, left), plot(outside, right)
        assert a.cmap(a.norm(0.25)) == b.cmap(b.norm(0.25))  # type: ignore[attr-defined]
        bars = [ax for ax in fig.axes if ax not in (left, right)]
        assert [ax._colorbar.extend for ax in bars] == ["neither", "both"]

    def test_structured_and_unstructured(self) -> None:
        """Ordered zones contour on their grid, FE zones on triangles.

        Demonstrates:
        - Nodal values make filled contours, cell values flat cells
        - ``levels``, ``vmin``, ``vmax`` and ``cmap`` set the colors
        """
        from matplotlib.collections import PolyCollection, QuadMesh
        from matplotlib.contour import QuadContourSet
        from matplotlib.tri import TriContourSet

        ds = _annulus()
        assert _artists(ds.plot("p"), QuadContourSet)
        assert _artists(ds.plot("c"), QuadMesh)
        fe = ds.to_fe()
        assert _artists(fe.plot("p"), TriContourSet)
        cells = _artists(fe.plot("c", cmap="magma"), PolyCollection)
        assert len(cells[0].get_array()) == 5 * 8
        assert cells[0].cmap.name == "magma"
        ax = fe.plot.contour("p", levels=[-1.0, 0.0, 1.0], vmin=-1, vmax=1)
        assert ax.figure.axes[1].get_ylim() == pytest.approx((-1.0, 1.0))

    def test_one_color_range(self) -> None:
        """All zones share the color range of a call, two calls two color bars.

        Demonstrates:
        - The range spans every zone, not each its own
        - A second variable on the same axes gets its own color bar and colormap
        """
        ds = _annulus()
        ds.add_variable("m", 0.0)
        other = ds.create_ordered_zone(
            title="far",
            data={
                "x": ds.zones[0]["x"] + 5,
                "y": ds.zones[0]["y"],
                "p": ds.zones[0]["p"] * 10,
                "m": np.ones((6, 9)),
            },
        )
        ax = ds.plot("p")
        bar = ax.figure.axes[1]
        low, high = bar.get_ylim()
        assert low <= float(np.min(other["p"])) and high >= float(np.max(other["p"]))
        ds.plot.contour("m", zones=["far"], ax=ax, cmap="magma")
        assert len(ax.figure.axes) == 3

    def test_blank_and_passive(self) -> None:
        """Blanked cells are hidden, a zone without the variable shows its mesh.

        Demonstrates:
        - A nodal criterion hides a cell when any of its nodes meets it
        """
        from matplotlib.collections import LineCollection, PolyCollection

        fe = _annulus().to_fe()
        ax = fe.plot.contour("c", blank=var("x") < 0)
        shown = sum(len(a.get_array()) for a in _artists(ax, PolyCollection))
        assert shown == 5 * 4
        ax = fe.plot.mesh(blank=var("x") < 0, color="r", linewidth=2)
        lines = _artists(ax, LineCollection)[0]
        assert lines.get_linewidth()[0] == 2
        fe.create_ordered_zone(
            title="dry", data={"x": np.zeros((2, 2)), "y": np.eye(2)}
        )
        ax = fe.plot("p")
        assert len(_artists(ax, LineCollection)) == 1

    def test_volumes(self) -> None:
        """Volume zones are hidden next to surfaces, alone they show outer faces.

        Demonstrates:
        - An ordered block, as FEBRICK, as FEMIXED of prisms and pyramids, and as
          polyhedra all show the faces of their outside only
        """
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        def faces(ax) -> int:
            ax.figure.canvas.draw()
            return sum(len(a.get_paths()) for a in _artists(ax, Poly3DCollection))

        ds = _block((4, 5, 3))
        outside = 2 * (3 * 4 + 4 * 2 + 3 * 2)
        assert faces(ds.plot("q")) == outside
        assert faces(ds.to_fe().plot("q")) == outside
        ds.create_ordered_zone(
            title="wall",
            data={"x": np.zeros((2, 2)), "y": np.eye(2), "z": np.ones((2, 2))},
        )
        assert faces(ds.plot()) == 1
        assert faces(ds.plot(zones=["block"])) == outside
        # Blanking an ordered volume numbers its cells as the faces do
        blanked = ds.plot.contour("q", zones=["block"], blank=var("x") >= 2)
        assert 0 < faces(blanked) < outside

        # Two tets listing their shared face in different orders: 6 outer faces
        tets = Dataset()
        tets.create_fe_zone(
            title="tets",
            zone_type="FETETRAHEDRON",
            data={
                "x": np.array([0.0, 1, 0, 0, 1]),
                "y": np.array([0.0, 0, 1, 0, 1]),
                "z": np.array([0.0, 0, 0, 1, 1]),
            },
            node_map=[[0, 1, 2, 3], [3, 1, 2, 4]],
        )
        tets.set_grid(x="x", y="y", z="z")
        node_map = np.asarray(tets.zones[0].node_map)
        expected = int(
            (
                tecio.cell_face_neighbors(node_map, tecio.ZoneType.FETETRAHEDRON) == -1
            ).sum()
        )
        assert faces(tets.plot()) == expected == 6

        mixed = Dataset()
        mixed.create_femixed_zone(
            title="mixed",
            data={
                "x": np.array([0.0, 1, 1, 0, 0, 1, 0.5]),
                "y": np.array([0.0, 0, 1, 1, 0, 0, 0.5]),
                "z": np.array([0.0, 0, 0, 0, 1, 1, 1.5]),
            },
            cell_shapes=["PYRAMID", "PRISM"],
            node_maps=[[[0, 1, 2, 3, 6]], [[0, 1, 4, 3, 2, 5]]],
        )
        mixed.set_grid(x="x", y="y", z="z")
        assert faces(mixed.plot()) > 0

        poly = Dataset()
        poly.create_poly_zone(
            title="tet",
            zone_type="FEPOLYHEDRON",
            data={
                "x": np.array([0.0, 1, 0, 0]),
                "y": np.array([0.0, 0, 1, 0]),
                "z": np.array([0.0, 0, 0, 1]),
            },
            face_nodes=[0, 1, 2, 0, 1, 3, 1, 2, 3, 0, 2, 3],
            face_node_counts=[3, 3, 3, 3],
            face_left_elements=[0, 0, 0, 0],
            face_right_elements=[-1, -1, -1, -1],
        )
        poly.set_grid(x="x", y="y", z="z")
        assert faces(poly.plot()) == 4

    def test_ordered_boundary(self) -> None:
        """The planes of an ordered volume are the faces found by matching cells."""
        from tecio.plotting._cells import outer_faces

        def faces(zone) -> set:
            (corners, cells), *_ = outer_faces(zone)
            return {
                (tuple(sorted(c)), int(o)) for c, o in zip(corners, cells, strict=True)
            }

        ds = _block((4, 5, 3))
        assert faces(ds.zones[0]) == faces(ds.to_fe().zones[0])

    def test_lines_and_polygons(self) -> None:
        """Line zones color segment by segment, polygons fan from their center.

        Demonstrates:
        - ``ds.plot("t")`` colors the trajectory of a line in 3-D
        """
        from matplotlib.collections import PolyCollection
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        t = np.linspace(0, 4 * np.pi, 40)
        ds = Dataset()
        ds.create_ordered_zone(
            title="helix", data={"x": np.cos(t), "y": np.sin(t), "z": t, "t": t}
        )
        ax = ds.plot("t")
        segments = _artists(ax, Line3DCollection)[0]
        np.testing.assert_allclose(segments.get_array(), (t[1:] + t[:-1]) / 2)

        square = Dataset()
        square.create_poly_zone(
            title="square",
            zone_type="FEPOLYGON",
            data={
                "x": np.array([0.0, 1, 1, 0]),
                "y": np.array([0.0, 0, 1, 1]),
                "c": np.array([3.0]),
            },
            locations={"c": "cell_centered"},
            face_nodes=[0, 1, 1, 2, 2, 3, 3, 0],
            face_left_elements=[0, 0, 0, 0],
            face_right_elements=[-1, -1, -1, -1],
        )
        square.set_grid(x="x", y="y")
        cells = _artists(square.plot("c"), PolyCollection)[0]
        assert len(cells.get_array()) == 1  # the cell, drawn by its outline

    def test_concave_polygons(self) -> None:
        """A concave polygonal cell is covered exactly, never beyond its edges.

        Demonstrates:
        - Edges chain into the cell's outline whichever way each runs
        - Nodal contours triangulate it by ear clipping
        """
        from tecio.plotting._cells import polygon_loops, triangles

        x = np.array([0.0, 3, 3, 2, 2, 1, 1, 0])
        y = np.array([0.0, 0, 3, 3, 1, 1, 3, 3])
        edges = np.column_stack([np.arange(8), (np.arange(8) + 1) % 8])
        edges[1::2] = edges[1::2, ::-1]  # every other edge stored backwards
        left = np.where(np.arange(8) % 2, -1, 0)
        u = Dataset()
        u.create_poly_zone(
            title="U",
            zone_type="FEPOLYGON",
            data={"x": x, "y": y, "p": x + y},
            face_nodes=edges.ravel(),
            face_left_elements=left,
            face_right_elements=np.where(left < 0, 0, -1),
        )
        u.set_grid(x="x", y="y")
        zone = u.zones[0]
        blocks = polygon_loops(zone)
        assert len(blocks) == 1 and blocks[0][0].shape == (1, 8)
        points = np.column_stack([x, y])
        tri, cell = triangles(blocks, points)
        a, b, c = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
        ab, ac = b - a, c - a
        area = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum()
        assert area == pytest.approx(7.0) and len(tri) == 6 and (cell == 0).all()
        u.plot.contour("p")

    def test_polygon_robustness(self) -> None:
        """Far from the origin and either way round a cell triangulates the same.

        Demonstrates:
        - A cell of two separate loops is left out with a warning
        """
        from tecio.plotting._cells import polygon_loops, triangles

        x = np.array([0.0, 3, 3, 2, 2, 1, 1, 0])[::-1] + 1e9
        y = np.array([0.0, 0, 3, 3, 1, 1, 3, 3])[::-1] + 1e9
        loop = np.column_stack([np.arange(8), (np.arange(8) + 1) % 8])
        blocks = [(np.arange(8)[None, :], np.array([0]))]
        points = np.column_stack([x, y])
        tri, _ = triangles(blocks, points)
        rel = points - points[0]
        a, b, c = rel[tri[:, 0]], rel[tri[:, 1]], rel[tri[:, 2]]
        ab, ac = b - a, c - a
        area = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]).sum()
        assert area == pytest.approx(7.0)
        assert len(loop) == 8

        two = Zone(
            "two loops",
            "FEPOLYGON",
            data={
                "x": np.array([0.0, 1, 0, 5, 6, 5]),
                "y": np.array([0.0, 0, 1, 0, 0, 1]),
            },
            face_nodes=[0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3],
            face_left_elements=[0] * 6,
            face_right_elements=[-1] * 6,
        )
        with pytest.warns(
            UserWarning, match="1 cell of polygonal zone .* not one closed loop"
        ):
            assert polygon_loops(two) == []

    def test_blank_polygons(self) -> None:
        """A nodal blank hides polygonal cells, other variables are not touched.

        Demonstrates:
        - A cell-centered contour of a polygonal zone that also has nodal data
        """
        from matplotlib.collections import PolyCollection

        two = Dataset()
        two.create_poly_zone(
            title="two",
            zone_type="FEPOLYGON",
            data={
                "x": np.array([0.0, 1, 2, 2, 1, 0]),
                "y": np.array([0.0, 0, 0, 1, 1, 1]),
                "p": np.arange(6.0),
                "c": np.array([1.0, 2.0]),
            },
            locations={"c": "cell_centered"},
            face_nodes=[0, 1, 1, 4, 4, 5, 5, 0, 1, 2, 2, 3, 3, 4],
            face_left_elements=[0, 0, 0, 0, 1, 1, 1],
            face_right_elements=[-1, 1, -1, -1, -1, -1, -1],
        )
        two.set_grid(x="x", y="y")
        for blank in (var("x") > 1.5, var("c") > 1.5):
            ax = two.plot.contour("c", blank=blank)
            shown = _artists(ax, PolyCollection)[0].get_array()
            np.testing.assert_array_equal(shown, [1.0])
        two.plot.contour("p", blank=var("x") > 1.5)

    def test_color_limits(self) -> None:
        """Given limits bound the colors exactly, wrong ones raise.

        Demonstrates:
        - Without limits the bands round outwards to nice values
        - The color range follows the cells shown, not those blanked
        """
        ds = _annulus()
        ax = ds.plot.contour("p", vmin=0.13, vmax=2.17, levels=4)
        assert ax.figure.axes[1].get_ylim() == pytest.approx((0.13, 2.17))
        for vmin, vmax in ((2.0, 1.0), (0.0, np.inf)):
            with pytest.raises(ValueError, match="color limits"):
                ds.plot.contour("p", vmin=vmin, vmax=vmax)
        fe = ds.to_fe()
        ax = fe.plot.contour("c", blank=var("x") < 0)
        low, _ = ax.figure.axes[1].get_ylim()
        assert low >= -0.5  # the cells at x < 0, down to -2, are hidden
        bar = ax.figure.axes[1]
        assert bar._colorbar.extend == "neither"  # nor arrows for hidden values

    def test_mistakes_and_warnings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A grid of one variable, a volume in 2-D, 2-D axes for a 3-D grid.

        Demonstrates:
        - Many polygons in 3-D warn that matplotlib is slow there
        """
        from tecio.plotting import _matplotlib

        with pytest.raises(ValueError, match="needs the variable"):
            _annulus().plot.contour(None)
        with pytest.raises(ValueError, match="grid of 2 or 3"):
            Zone("z", data={"x": np.zeros((2, 2))}).plot.mesh()
        block = _block()
        block.set_grid(x="x", y="y")
        with pytest.raises(ValueError, match="needs a grid of 3"):
            block.plot.mesh()
        with pytest.raises(ValueError, match="3-D axes"):
            _block().plot(ax=plt.figure().add_subplot())
        monkeypatch.setattr(_matplotlib, "LARGE_3D", 10)
        with pytest.warns(UserWarning, match="slow"):
            _block().plot()


# ======================================================================================
# Backends
# ======================================================================================


class TestBackends:
    """Another library draws the same spec."""

    def test_custom_backend(self) -> None:
        """A backend gets the lines and labels, as arrays and strings.

        Demonstrates:
        - ``register_backend`` and ``backend=``, ``set_backend`` for all plots
        """

        class Recorder:
            def draw_lines(self, spec, ax=None, legend=None, **kwargs):
                return spec, kwargs

        register_backend("recorder", Recorder())
        spec, kwargs = _waves().plot.line(backend="recorder", width=3)
        assert [line.label for line in spec.lines] == ["sin", "cos"]
        assert spec.xlabel == "x" and kwargs == {"width": 3}
        set_backend("recorder")
        try:
            assert _waves().plot()[0].ylabels == [("y", "")]
        finally:
            set_backend("matplotlib")
        with pytest.raises(ValueError, match="No plotting backend 'nope'"):
            _waves().plot.line(backend="nope")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
