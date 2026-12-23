"""Criteria on the values of variables, for filtering and blanking.

``tecio.var("Mach") > 1.2`` is a :class:`Criterion`: it names variables instead of
holding arrays, so one criterion applies to every zone of a dataset. Criteria
combine with ``&``, ``|`` and ``~``. :meth:`Criterion.mask` evaluates one in a zone.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation, ZoneType
from ._variable import as_value_location

if TYPE_CHECKING:
    from ._zone import Zone

__all__ = ["ANYWHERE", "Criterion", "Var", "cell_mask", "face_nodes", "var"]

Mask = npt.NDArray[np.bool_]
CellRule = Literal["all", "any"]
#: Location of a result that is the same everywhere, from a passive variable: a
#: 0-d mask that fits either location
ANYWHERE = None

_COMPARISONS: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    ">=": operator.ge,
    ">": operator.gt,
}
# The comparison that gives the same result with the operands swapped
_SWAPPED = {"<": ">", "<=": ">=", "==": "==", "!=": "!=", ">=": "<=", ">": "<"}


def var(name: str) -> Var:
    """Return a variable to compare, by name, for a :class:`Criterion`.

    Compare it with a number or another variable with ``<``, ``<=``, ``==``,
    ``!=``, ``>=`` or ``>``, and combine the results with ``&`` (and), ``|`` (or)
    and ``~`` (not). Use parentheses around each comparison, ``&`` and ``|`` bind
    tighter than comparisons in Python. ``and``, ``or``, ``not`` and chained
    comparisons such as ``1 < var("M") < 2`` raise :class:`TypeError`.

    Raises:
        TypeError: If *name* is not a string.

    Example:
        >>> supersonic = tecio.var("Mach") > 1.0
        >>> above = (tecio.var("y") >= tecio.var("x")) & ~supersonic
    """
    if not isinstance(name, str):
        raise TypeError(f"A variable is named by a string, got {name!r}.")
    return Var(name)


class Var:
    """A variable named in a :class:`Criterion`, made by :func:`tecio.var`."""

    __slots__ = ("name",)
    __hash__ = None  # type: ignore[assignment]  # == builds a criterion

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"var({self.name!r})"

    def __bool__(self) -> bool:
        raise TypeError(
            f"{self!r} has no truth value. Compare it, as var({self.name!r}) > 0."
        )

    def _compare(self, op: str, other: object) -> Criterion:
        if isinstance(other, Var):
            return _Compare(op, self, other)
        if isinstance(other, (bool, np.bool_)) or not isinstance(other, Real):
            raise TypeError(
                f"var({self.name!r}) compares with a number or another var(), "
                f"got {other!r}."
            )
        return _Compare(op, self, float(other))

    def __lt__(self, other: object) -> Criterion:
        return self._compare("<", other)

    def __le__(self, other: object) -> Criterion:
        return self._compare("<=", other)

    def __eq__(self, other: object) -> Criterion:  # ty: ignore[incompatible-method-override]
        return self._compare("==", other)

    def __ne__(self, other: object) -> Criterion:  # ty: ignore[incompatible-method-override]
        return self._compare("!=", other)

    def __ge__(self, other: object) -> Criterion:
        return self._compare(">=", other)

    def __gt__(self, other: object) -> Criterion:
        return self._compare(">", other)


class Criterion:
    """A condition on the values of variables, evaluated in each zone.

    Made by comparing :func:`tecio.var` with a number or another variable, and
    combined with ``&``, ``|`` and ``~``. It holds names, not values, so it
    applies to any zone that has the variables.

    How values count:

    * ``nan`` compares as NumPy does: false, except for ``!=``. So
      ``~(var("p") > 1)`` is true where ``p`` is ``nan``.
    * A variable that is passive in the zone counts as ``nan`` everywhere.
    * A variable compared with another must have the same value location.
    * Combining a nodal result with a cell-centered one makes the nodal one a
      cell result first, see :meth:`mask`. ``~`` flips the rule for what is
      inside it, so ``(~c).mask(z, cells="all")`` is ``~c.mask(z, cells="any")``.
    """

    __slots__ = ()
    __hash__ = None  # type: ignore[assignment]

    def __and__(self, other: object) -> Criterion:
        if not isinstance(other, Criterion):
            return NotImplemented
        return _Combine("&", self, other)

    def __or__(self, other: object) -> Criterion:
        if not isinstance(other, Criterion):
            return NotImplemented
        return _Combine("|", self, other)

    def __invert__(self) -> Criterion:
        return _Not(self)

    def __bool__(self) -> bool:
        raise TypeError(
            f"The criterion {self!r} has no truth value. Combine criteria with & "
            "(and), | (or) and ~ (not), and compare one variable at a time: "
            "(var('M') > 1) & (var('M') < 2)."
        )

    def mask(
        self,
        zone: Zone,
        location: ValueLocation | str | None = None,
        cells: CellRule = "all",
    ) -> Mask:
        """Return where the criterion is true in *zone*, as a boolean array.

        The array has the shape of the zone's arrays at that location, so it
        indexes them: ``zone["p"][mask]``.

        Args:
            zone: The zone to evaluate in.
            location: Location of the result. By default it is nodal if every
                variable compared is nodal, cell-centered otherwise.
            cells: How a nodal result becomes a cell result: ``"all"``, a cell is
                true when all its nodes are, or ``"any"``, when any of its nodes
                is.

        Returns:
            The boolean array.

        Raises:
            KeyError: If the zone has no variable of that name.
            ValueError: If two variables compared are at different locations, a
                nodal result is asked of a cell-centered one, or *cells* is not
                ``"all"`` or ``"any"``.

        Example:
            >>> crit = tecio.var("Mach") > 1.2
            >>> fast = zone["p"][crit.mask(zone)]
        """
        if cells not in ("all", "any"):
            raise ValueError(f"cells is 'all' or 'any', got {cells!r}.")
        values, at = self._evaluate(zone, cells)
        target = None if location is None else as_value_location(location)
        if at is ANYWHERE:
            # Passive everywhere it looks: the same value at every node or cell
            shape = (
                zone.cell_shape if target is ValueLocation.CELL_CENTERED else zone.shape
            )
            return np.full(shape, bool(values))
        if target is None or target is at:
            return values
        if target is ValueLocation.NODAL:
            raise ValueError(
                f"{self!r} is cell-centered in zone {zone.title!r}, it has no value "
                "at the nodes."
            )
        return cell_mask(zone, values, cells)

    def _evaluate(
        self, zone: Zone, cells: CellRule
    ) -> tuple[Mask, ValueLocation | None]:
        """Return the result in *zone* and its location.

        The location is :data:`ANYWHERE` for a 0-d result that is the same at every
        node and cell, as a comparison of a passive variable is.
        """
        raise NotImplementedError  # pragma: no cover


class _Compare(Criterion):
    __slots__ = ("left", "op", "right")

    def __init__(self, op: str, left: Var, right: Var | float) -> None:
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        right = self.right.name if isinstance(self.right, Var) else repr(self.right)
        return f"({self.left.name} {self.op} {right})"

    def _evaluate(
        self, zone: Zone, cells: CellRule
    ) -> tuple[Mask, ValueLocation | None]:
        left, at = _values(zone, self.left.name)
        right: Any = self.right
        if isinstance(right, Var):
            right, right_at = _values(zone, right.name)
            if at is ANYWHERE:
                at = right_at
            elif right_at is not ANYWHERE and right_at is not at:
                raise ValueError(
                    f"{self!r} compares a {at.name.lower()} variable with a "
                    f"{right_at.name.lower()} one in zone {zone.title!r}. Make a "
                    "variable at the other location first, with zone[name]."
                    "as_nodal() or as_cell_centered()."
                )
        with np.errstate(invalid="ignore"):
            result = _COMPARISONS[self.op](left, right)
        return np.asarray(result, dtype=bool), at


class _Combine(Criterion):
    __slots__ = ("left", "op", "right")

    def __init__(self, op: str, left: Criterion, right: Criterion) -> None:
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"({self.left!r} {self.op} {self.right!r})"

    def _evaluate(
        self, zone: Zone, cells: CellRule
    ) -> tuple[Mask, ValueLocation | None]:
        left, left_at = self.left._evaluate(zone, cells)
        right, right_at = self.right._evaluate(zone, cells)
        at = left_at
        if ANYWHERE in (left_at, right_at):
            at = right_at if left_at is ANYWHERE else left_at  # 0-d broadcasts
        elif left_at is not right_at:
            at = ValueLocation.CELL_CENTERED
            if left_at is ValueLocation.NODAL:
                left = cell_mask(zone, left, cells)
            else:
                right = cell_mask(zone, right, cells)
        result = left & right if self.op == "&" else left | right
        return result, at


class _Not(Criterion):
    __slots__ = ("inner",)

    def __init__(self, inner: Criterion) -> None:
        self.inner = inner

    def __repr__(self) -> str:
        return f"~{self.inner!r}"

    def _evaluate(
        self, zone: Zone, cells: CellRule
    ) -> tuple[Mask, ValueLocation | None]:
        # A cell is not all true when any is false: the rule flips, as De Morgan
        values, at = self.inner._evaluate(zone, "any" if cells == "all" else "all")
        return ~values, at


def _values(zone: Zone, name: str) -> tuple[npt.NDArray[Any], ValueLocation | None]:
    """Return the values of variable *name* in *zone* and their location.

    A passive variable is a 0-d ``nan`` at :data:`ANYWHERE`: it has no location of
    its own, so it takes that of what it is compared or combined with.

    Raises:
        KeyError: If the zone has no variable *name*.
    """
    if name not in zone:
        raise KeyError(f"Zone {zone.title!r} has no variable {name!r}.")
    values = zone.get_array(name)
    if values is None:
        return np.asarray(np.nan), ANYWHERE
    return np.asarray(values), zone.variables[name].value_location


def cell_mask(zone: Zone, nodal: Mask, cells: CellRule = "all") -> Mask:
    """Return the cell mask of the nodal mask *nodal* of *zone*.

    A cell is true when all its nodes are (``cells="all"``) or any of them is
    (``"any"``).

    Raises:
        ValueError: If a classic FE zone has no node map yet.
    """
    reduce = np.logical_and if cells == "all" else np.logical_or
    zone_type = zone.zone_type
    if zone_type is ZoneType.ORDERED:
        result = np.asarray(nodal, dtype=bool)
        for axis in range(result.ndim):
            if result.shape[axis] > 1:
                lower = [slice(None)] * result.ndim
                upper = list(lower)
                lower[axis], upper[axis] = slice(None, -1), slice(1, None)
                result = reduce(result[tuple(lower)], result[tuple(upper)])
        return result
    if zone_type is ZoneType.FEMIXED:
        maps = zone.node_maps or ()
        if not maps:
            return np.zeros(0, dtype=bool)
        return np.concatenate([_reduce_rows(nodal[m], cells) for m in maps])
    if zone_type in (ZoneType.FEPOLYGON, ZoneType.FEPOLYHEDRON):
        return _poly_cell_mask(zone, np.asarray(nodal, dtype=bool), cells)
    node_map = zone.node_map
    if node_map is None:
        raise ValueError(f"Zone {zone.title!r} has no node map yet.")
    return _reduce_rows(nodal[node_map], cells)


def _reduce_rows(corners: Mask, cells: CellRule) -> Mask:
    """Return whether all or any of the entries of each row of *corners* is true."""
    return np.asarray(corners.all(axis=1) if cells == "all" else corners.any(axis=1))


def face_nodes(zone: Zone) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return the nodes of the faces of a polygonal or polyhedral zone.

    Returns:
        The nodes of all faces, one after the other, and the node count of each.
    """
    nodes = np.asarray(zone.face_nodes, dtype=np.int64)
    counts = zone.face_node_counts
    if counts is None:  # polygon edges have 2 nodes
        return nodes, np.full(len(nodes) // 2, 2, dtype=np.int64)
    return nodes, np.asarray(counts, dtype=np.int64)


def _poly_cell_mask(zone: Zone, nodal: Mask, cells: CellRule) -> Mask:
    """Return the cell mask of a polygonal or polyhedral zone, by its faces' nodes."""
    nodes, counts = face_nodes(zone)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    every = cells == "all"
    reduce = np.logical_and if every else np.logical_or
    faces = reduce.reduceat(nodal[nodes], starts) if len(nodes) else np.zeros(0, bool)
    result = np.full(zone.num_elements, every)
    for side in (zone.face_left_elements, zone.face_right_elements):
        elements = np.asarray(side, dtype=np.int64)
        valid = elements >= 0  # negative: no cell, or a cell of another zone
        reduce.at(result, elements[valid], faces[valid])
    return result
