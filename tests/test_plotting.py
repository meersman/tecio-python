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
        with pytest.raises(NotImplementedError, match="Coloring"):
            _waves().plot("y")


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
        with pytest.raises(NotImplementedError, match="Only line plots"):
            ds.plot(zones=["sheet"])
        with pytest.raises(ValueError, match="Unknown kind"):
            ds.plot(kind="pie")
        zone = ds.zones["sin"]
        zone["c"] = zone["y"].as_cell_centered()
        with pytest.raises(ValueError, match="other location"):
            ds.plot.line(y="c", zones=["sin"])


# ======================================================================================
# Which zones show
# ======================================================================================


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


def test_import_does_not_load_matplotlib() -> None:
    """``import tecio`` works without matplotlib, it is loaded to draw."""
    code = "import sys, tecio; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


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
