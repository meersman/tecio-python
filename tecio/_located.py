"""What ``zone[name]`` returns: located arrays and passive variables.

``zone["p"]`` gives a :class:`Located` array, a NumPy view of the stored data that also
knows its value location, nodal or cell-centered. It behaves as a NumPy array, except
that arithmetic between values at different locations raises, with a hint to convert
one with :meth:`Located.as_nodal` or :meth:`Located.as_cell_centered`.

A variable without data in the zone gives a :class:`PassiveVariable`. It behaves as an
empty array that bypasses all checks: reductions give ``nan``, arithmetic with it
gives a passive variable again, and assigning that to a new variable makes it passive.

Data shared between zones is guarded here. A zone that shares data with an earlier
zone gets a read-only view, and an in-place operator on it returns a new array, which
the zone stores when the result is assigned back, as ``zone["x"] *= 2`` does. Changing
the zone that owns the data in place warns, since every sharing zone sees the change.
"""

from __future__ import annotations

import contextlib
import contextvars
import warnings
import weakref
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from ._constants import ValueLocation

if TYPE_CHECKING:
    from ._zone import Zone

__all__ = [
    "Located",
    "PassiveVariable",
    "SharingWarning",
    "ignore_divide_by_zero",
]

CONVERSION_METHODS: tuple[str, ...] = ("average", "inverse_distance")


class SharingWarning(UserWarning):
    """Data shared between zones is changed in place or is no longer shared."""


# --------------------------------------------------------------------------------------
# Division by zero
# --------------------------------------------------------------------------------------

# (clamp divisions, dtype whose largest value limits the clamp or None)
_CLAMP: contextvars.ContextVar[tuple[bool, np.dtype[Any] | None]] = (
    contextvars.ContextVar("tecio_clamp_division", default=(False, None))
)


@contextlib.contextmanager
def ignore_divide_by_zero() -> Generator[None]:
    """Clamp the result of a division by zero instead of giving ``inf`` or ``nan``.

    Inside the block, a division of values read from a zone, such as
    ``zone["p"] / zone["rho"]``, gives 0 for 0/0 and the largest value of the dtype,
    with the sign of the numerator, for N/0. A ``nan`` numerator stays ``nan``. Only
    divisions with at least one value from a zone are caught, a division of two plain
    NumPy arrays is not. It applies to the current thread or task only.

    Example:
        >>> with tecio.ignore_divide_by_zero():
        ...     for zone in ds.zones:
        ...         zone["q"] = zone["p"] / zone["rho"]
    """
    token = _CLAMP.set((True, None))
    try:
        yield
    finally:
        _CLAMP.reset(token)


@contextlib.contextmanager
def clamp_division(dtype: npt.DTypeLike | None) -> Generator[None]:
    """Clamp divisions like :func:`ignore_divide_by_zero`, within the range of *dtype*."""
    limit = None if dtype is None else np.dtype(dtype)
    token = _CLAMP.set((True, limit))
    try:
        yield
    finally:
        _CLAMP.reset(token)


def _clamped_divide(a: Any, b: Any, limit: np.dtype[Any] | None) -> Any:
    """Return ``a / b`` with a zero divisor clamped, see :func:`ignore_divide_by_zero`."""
    with np.errstate(divide="ignore", invalid="ignore"):
        res = np.true_divide(a, b)
    if not isinstance(res, np.ndarray) or res.dtype.kind != "f":
        return res
    zero = np.broadcast_to(np.asarray(b) == 0, res.shape)
    if zero.any():
        numerator = np.broadcast_to(np.asarray(a), res.shape)[zero]
        biggest = float(np.finfo(res.dtype).max)
        if limit is not None and limit.kind == "f":
            biggest = min(biggest, float(np.finfo(limit).max))
        fixed = np.where(numerator == 0, 0.0, np.copysign(biggest, numerator))
        fixed = fixed.astype(res.dtype)
        fixed[np.isnan(numerator)] = np.nan
        res[zero] = fixed
    return res


# --------------------------------------------------------------------------------------
# Sharing guard
# --------------------------------------------------------------------------------------

_INPLACE_OPS: tuple[str, ...] = (
    "add",
    "sub",
    "mul",
    "truediv",
    "floordiv",
    "mod",
    "pow",
    "lshift",
    "rshift",
    "and",
    "xor",
    "or",
    "matmul",
)


def _inplace_method(name: str) -> Callable[[Any, Any], Any]:
    in_place = getattr(np.ndarray, f"__i{name}__")
    plain = getattr(np.ndarray, f"__{name}__")

    def method(self: Any, other: Any) -> Any:
        role = self._role
        if role == "sharer":
            # A new array, which the zone stores when it is assigned back
            return plain(self, other)
        result = in_place(self, other)
        if role == "source" and not isinstance(self, Located):
            # A located array warns where its ufunc is called
            warnings.warn(self._note, SharingWarning, stacklevel=2)
        return result

    method.__name__ = f"__i{name}__"
    return method


class _Guard:
    """Mixin for arrays that hold data other zones may share.

    ``_role`` is ``"source"`` for the zone that owns shared data, ``"sharer"`` for a
    zone that shares it and ``None`` otherwise.
    """

    _role: str | None
    _note_source: str | Callable[[], str]
    _stored: npt.NDArray[Any] | None

    @property
    def _note(self) -> str:
        """What to say about writing to shared data, made when it is needed."""
        source = self._note_source
        return str(source() if callable(source) else source)

    def _set_guard(
        self,
        stored: npt.NDArray[Any],
        role: str | None,
        note: str | Callable[[], str],
    ) -> None:
        self._stored = stored
        self._role = role
        self._note_source = note
        if role == "sharer":
            cast("np.ndarray", self).flags.writeable = False

    def _begin_write(self) -> bool:
        """Check that this array may be written to.

        Returns:
            Whether the write is to be reported with a warning, for the owner of
            shared data.

        Raises:
            ValueError: If the array is shared from another zone.
        """
        if self._role == "sharer":
            raise ValueError(self._note)
        return self._role == "source"

    def _guarded_setitem(self, key: Any, value: Any) -> None:
        role = self._role
        if role == "sharer":
            raise ValueError(self._note)
        np.ndarray.__setitem__(cast("np.ndarray", self), key, value)
        if role == "source":
            warnings.warn(self._note, SharingWarning, stacklevel=3)


for _name in _INPLACE_OPS:
    setattr(_Guard, f"__i{_name}__", _inplace_method(_name))
del _name


class SharedArray(_Guard, np.ndarray):
    """A connectivity array that other zones may share, read-only for those that do."""

    def __array_finalize__(self, obj: Any) -> None:
        self._role = None
        self._note_source = ""
        self._stored = None

    def __setitem__(self, key: Any, value: Any) -> None:
        self._guarded_setitem(key, value)

    def __repr__(self) -> str:
        return repr(self.view(np.ndarray))


def guard_array(
    array: npt.NDArray[Any], role: str | None, note: str
) -> npt.NDArray[Any]:
    """Return *array* itself, or a guarded view of it when it is shared."""
    if role is None:
        return array
    view = array.view(SharedArray)
    view._set_guard(array, role, note)
    return view  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# Located arrays
# --------------------------------------------------------------------------------------

# NumPy functions that write into their first argument
_MUTATORS: frozenset[Callable[..., Any]] = frozenset({
    np.copyto,
    np.put,
    np.place,
    np.putmask,
    np.fill_diagonal,
    np.put_along_axis,
})
# NumPy functions that keep every value where it is, so the result is still located.
# Any other function gives a plain array, since its values may no longer be in the
# order, or the number, of the zone's nodes or cells.
_ELEMENTWISE: frozenset[Callable[..., Any]] = frozenset({
    np.copy,
    np.clip,
    np.round,
    np.around,
    np.nan_to_num,
    np.real,
    np.imag,
    np.conj,
    np.where,
})
# Methods that reorder, reshape or select values, and so give a plain array
_PLAIN_METHODS: tuple[str, ...] = (
    "reshape",
    "transpose",
    "swapaxes",
    "ravel",
    "flatten",
    "squeeze",
    "repeat",
    "take",
    "compress",
    "diagonal",
    "searchsorted",
)
# Methods that change the array in place
_WRITING_METHODS: tuple[str, ...] = ("sort", "put", "partition")


def _located_in(item: Any) -> Iterator[Located]:
    """Yield the located arrays in *item*, also inside lists, tuples and mappings."""
    if isinstance(item, Located):
        yield item
    elif isinstance(item, (list, tuple)):
        for sub in item:
            yield from _located_in(sub)
    elif isinstance(item, dict):
        for sub in item.values():
            yield from _located_in(sub)


def _plain(item: Any) -> Any:
    """Return *item* with every located array in it as a plain view."""
    if isinstance(item, Located):
        return item.view(np.ndarray)
    if isinstance(item, (list, tuple)):
        return type(item)(_plain(sub) for sub in item)
    if isinstance(item, dict):
        return {key: _plain(sub) for key, sub in item.items()}
    return item


def _mixed(locations: Iterable[ValueLocation | None]) -> ValueError:
    """Return the error for values at different locations."""
    names = sorted(loc.name for loc in locations if loc is not None)
    return ValueError(
        f"Cannot combine values at {names[0]} and {names[1]}, convert one "
        "with as_nodal() or as_cell_centered()."
    )


class Located(_Guard, np.ndarray):
    """A NumPy view of a zone's variable data that knows its value location.

    Everything works as for an :class:`numpy.ndarray`. Arithmetic keeps the location,
    slices, masks, reductions and everything that moves or reshapes the values
    (``T``, ``reshape``, ``ravel``, ``np.sort``, ``np.dot``, ``np.concatenate``, ...)
    give plain arrays and scalars. Values at different locations cannot be combined,
    in arithmetic or by a NumPy function, convert one first.

    Writes into data that zones share are guarded, whether made by an operator, a
    ufunc with ``out=`` or ``at``, item assignment, ``fill``, ``sort``, ``put``,
    ``partition``, ``np.copyto`` or ``np.put``: the owner of the data warns, a zone
    that shares it raises. A view that was taken as a plain array before the data was
    shared (``np.asarray(zone["p"])``, ``.view(np.ndarray)``, ``.base``) writes to the
    same memory and cannot be guarded, as with any NumPy array. Values of unrelated
    zones with the same shape and location can be combined, as the difference between
    two time steps is.

    Example:
        >>> q = zone["p"].as_nodal() * zone["x"]
        >>> zone["q"] = q  # nodal, since q is
    """

    _loc: ValueLocation | None
    _zone: weakref.ReferenceType[Zone] | None
    _name: str | None

    def __array_finalize__(self, obj: Any) -> None:
        self._loc = getattr(obj, "_loc", None)
        self._zone = getattr(obj, "_zone", None)
        self._name = getattr(obj, "_name", None)
        self._role = None
        self._note_source = ""
        self._stored = None

    @classmethod
    def wrap(
        cls,
        values: npt.NDArray[Any],
        location: ValueLocation,
        zone: Zone | None = None,
        name: str | None = None,
        role: str | None = None,
        note: str | Callable[[], str] = "",
    ) -> Located:
        """Return *values* as a located array that views the same memory."""
        out = values.view(cls)
        out._loc = location
        out._zone = None if zone is None else weakref.ref(zone)
        out._name = name
        out._set_guard(values, role, note)
        return out

    @property
    def location(self) -> ValueLocation | None:
        """NODAL or CELL_CENTERED, ``None`` for an array that came from nowhere."""
        return self._loc

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        if method == "__call__":
            for item in inputs:
                if isinstance(item, PassiveVariable):
                    return item
        located = [i for i in inputs if isinstance(i, Located)]
        outs = kwargs.get("out", ())
        located += [o for o in outs if isinstance(o, Located)]
        locations = {i._loc for i in located if i._loc is not None}
        if len(locations) > 1:
            raise _mixed(locations)
        # Every array this call writes into: out=, and the first argument of at()
        written = [o for o in outs if isinstance(o, Located)]
        if method == "at" and isinstance(inputs[0], Located):
            written.append(inputs[0])
        report = [o for o in written if o._begin_write()]
        plain = [i.view(np.ndarray) if isinstance(i, Located) else i for i in inputs]
        if outs:
            kwargs["out"] = tuple(
                o.view(np.ndarray) if isinstance(o, Located) else o for o in outs
            )
        clamp, limit = _CLAMP.get()
        if (
            clamp
            and ufunc is np.true_divide
            and method == "__call__"
            and len(plain) == 2
        ):
            result = _clamped_divide(plain[0], plain[1], limit)
            if outs and isinstance(result, np.ndarray):
                np.copyto(kwargs["out"][0], result, casting="unsafe")
        else:
            result = getattr(ufunc, method)(*plain, **kwargs)
        for item in report:
            warnings.warn(item._note, SharingWarning, stacklevel=2)
        wrap = None
        if method == "__call__" and locations and ufunc.signature is None:
            first = located[0]
            location = next(iter(locations))
            zone = next((i._zone for i in located if i._zone is not None), None)
            shape = first.shape

            def wrap(item: Any) -> Any:
                if isinstance(item, np.ndarray) and item.shape == shape:
                    out = item.view(Located)
                    out._loc = location
                    out._zone = zone
                    out._name = None
                    return out
                return item

        if outs:
            # The arrays given come back as they are, an output left as None is new
            made = result if isinstance(result, tuple) else (result,)
            given = tuple(
                o if o is not None else (wrap(r) if wrap else r)
                for o, r in zip(outs, made, strict=True)
            )
            return given[0] if len(given) == 1 else given
        if wrap is None:
            return result
        if isinstance(result, tuple):
            return tuple(wrap(item) for item in result)
        return wrap(result)

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: Iterable[type],
        args: Iterable[Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        args = tuple(args)
        located = list(_located_in((args, dict(kwargs))))
        locations = {i._loc for i in located if i._loc is not None}
        if len(locations) > 1:
            raise _mixed(locations)
        report = False
        if func in _MUTATORS and args and isinstance(args[0], Located):
            report = args[0]._begin_write()
        result = func(*_plain(args), **_plain(dict(kwargs)))
        if report:
            warnings.warn(args[0]._note, SharingWarning, stacklevel=2)
        if (
            func in _ELEMENTWISE
            and len(locations) == 1
            and isinstance(result, np.ndarray)
            and result.shape == located[0].shape
        ):
            return located[0]._like(result, locations.pop())
        return result

    def _like(self, values: npt.NDArray[Any], location: ValueLocation) -> Located:
        """Return *values*, which hold this array's values in place, as located."""
        out = values.view(Located)
        out._loc = location
        out._zone = self._zone
        out._name = None
        return out

    @property
    def T(self) -> Any:  # noqa: N802
        """The transpose, a plain array: the values are no longer in zone order."""
        return self.view(np.ndarray).T

    def fill(self, value: Any) -> None:
        """Fill with *value*, see :meth:`numpy.ndarray.fill`."""
        report = self._begin_write()
        self.view(np.ndarray).fill(value)
        if report:
            warnings.warn(self._note, SharingWarning, stacklevel=2)

    def __getitem__(self, key: Any) -> Any:
        # A slice or a mask is no longer a whole variable
        return self.view(np.ndarray)[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._guarded_setitem(key, value)

    def __repr__(self) -> str:
        return repr(self.view(np.ndarray))

    def __str__(self) -> str:
        return str(self.view(np.ndarray))

    def _owner_zone(self) -> Zone:
        ref = self._zone
        zone = None if ref is None else ref()
        if zone is None:
            raise ValueError(
                "This array does not belong to a zone, so its value location cannot "
                "be converted. Use values read from a zone, zone['p']."
            )
        return zone

    def as_nodal(self, method: str = "average") -> Located:
        """Return the values at the nodes of the zone.

        Values that are nodal already are returned as they are. Cell-centered values
        are combined for each node from the cells around it.

        Args:
            method: ``"average"`` is the mean of the cells around the node.
                ``"inverse_distance"`` weights each cell by one over the distance
                from the node to the cell center, which needs the grid variables, see
                :meth:`~tecio.Dataset.set_grid`. Boundary nodes use the cells that
                exist, and a node that no cell uses is ``nan``.

        Returns:
            A new nodal array, ``float32`` for ``float32`` values, else ``float64``.

        Raises:
            ValueError: If the array has no zone or *method* is unknown.
        """
        if method not in CONVERSION_METHODS:
            raise ValueError(
                f"method must be one of {CONVERSION_METHODS}, got {method!r}"
            )
        if self._loc is ValueLocation.NODAL:
            return self
        from ._convert import cell_to_nodal

        zone = self._owner_zone()
        out = cell_to_nodal(zone, self.view(np.ndarray), method)
        return Located.wrap(out, ValueLocation.NODAL, zone, self._name)

    def as_cell_centered(self, method: str = "average") -> Located:
        """Return the values at the cell centers of the zone.

        Values that are cell-centered already are returned as they are. Nodal values
        are averaged over the corners of each cell.

        Args:
            method: ``"average"``, the only method.

        Returns:
            A new cell-centered array, ``float32`` for ``float32`` values, else
            ``float64``.

        Raises:
            ValueError: If the array has no zone or *method* is unknown.
        """
        if method != "average":
            raise ValueError(f"method must be 'average', got {method!r}")
        if self._loc is ValueLocation.CELL_CENTERED:
            return self
        from ._convert import nodal_to_cell

        zone = self._owner_zone()
        out = nodal_to_cell(zone, self.view(np.ndarray))
        return Located.wrap(out, ValueLocation.CELL_CENTERED, zone, self._name)


def _plain_method(name: str) -> Callable[..., Any]:
    def method(self: Located, *args: Any, **kwargs: Any) -> Any:
        return getattr(self.view(np.ndarray), name)(*args, **kwargs)

    method.__name__ = name
    method.__doc__ = f"A plain array, see :meth:`numpy.ndarray.{name}`."
    return method


def _writing_method(name: str) -> Callable[..., Any]:
    def method(self: Located, *args: Any, **kwargs: Any) -> Any:
        report = self._begin_write()
        result = getattr(self.view(np.ndarray), name)(*args, **kwargs)
        if report:
            warnings.warn(self._note, SharingWarning, stacklevel=2)
        return result

    method.__name__ = name
    method.__doc__ = f"Guarded for shared data, see :meth:`numpy.ndarray.{name}`."
    return method


for _name in _PLAIN_METHODS:
    setattr(Located, _name, _plain_method(_name))
for _name in _WRITING_METHODS:
    setattr(Located, _name, _writing_method(_name))
del _name


# --------------------------------------------------------------------------------------
# Passive variables
# --------------------------------------------------------------------------------------

# Methods whose result for a passive variable is a passive variable
_PASSIVE_SAME: frozenset[str] = frozenset({
    "copy",
    "astype",
    "ravel",
    "flatten",
    "reshape",
    "squeeze",
    "transpose",
    "clip",
    "round",
    "view",
    "conj",
    "conjugate",
    "swapaxes",
    "repeat",
    "take",
    "cumsum",
    "cumprod",
    "as_nodal",
    "as_cell_centered",
})
_PASSIVE_NAN: frozenset[str] = frozenset({"max", "min", "mean", "std", "var"})


def _passive_binary(name: str) -> Callable[[Any, Any], Any]:
    def method(self: PassiveVariable, other: Any) -> PassiveVariable:
        return self

    method.__name__ = name
    return method


class PassiveVariable:
    """A variable that has no data in a zone, returned by ``zone[name]``.

    It behaves as an empty array that bypasses every check. Shape, size and length are
    zero, ``max``, ``min``, ``mean``, ``std`` and ``var`` give ``nan``, ``sum`` gives
    zero, ``any`` is false and ``all`` is true. Arithmetic, comparison and NumPy
    functions on it give a passive variable again, so ``zone["q"] = zone["a"] +
    zone["b"]`` makes ``q`` passive when ``a`` or ``b`` is. Assign data to the
    variable with ``zone[name] = values``.

    Example:
        >>> np.nanmax([z["p"].max() for z in ds.zones])  # passive zones are skipped
    """

    __slots__ = ("_name", "_zone_ref", "_zone_index")
    __array_priority__ = 1000.0

    def __init__(self, name: str, zone: str, zone_index: int | None = None) -> None:
        self._name = name
        self._zone_ref = zone
        self._zone_index = zone_index

    @property
    def name(self) -> str:
        """Name of the variable."""
        return self._name

    def _target(self) -> str:
        if self._zone_index is None:
            return f"zone[{self._name!r}]"
        return f"ds.zones[{self._zone_index}][{self._name!r}]"

    def __repr__(self) -> str:
        return f"Passive. Use {self._target()} = ... to set data."

    __str__ = __repr__

    # -- Array interface ---------------------------------------------------------------

    @staticmethod
    def _empty(dtype: npt.DTypeLike | None = None) -> npt.NDArray[Any]:
        return np.empty(0, dtype=np.float64 if dtype is None else dtype)

    def __array__(
        self, dtype: npt.DTypeLike | None = None, copy: bool | None = None
    ) -> npt.NDArray[Any]:
        return self._empty(dtype)

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        if method == "__call__":
            return self
        plain = [self._empty() if isinstance(i, PassiveVariable) else i for i in inputs]
        return getattr(ufunc, method)(*plain, **kwargs)

    @property
    def shape(self) -> tuple[int, ...]:
        """``(0,)``."""
        return (0,)

    @property
    def size(self) -> int:
        """0."""
        return 0

    @property
    def ndim(self) -> int:
        """1."""
        return 1

    @property
    def dtype(self) -> np.dtype[Any]:
        """``float64``, the type of a passive variable."""
        return np.dtype(np.float64)

    @property
    def nbytes(self) -> int:
        """0."""
        return 0

    @property
    def T(self) -> PassiveVariable:  # noqa: N802
        """The variable itself."""
        return self

    def __len__(self) -> int:
        return 0

    def __bool__(self) -> bool:
        return False

    def __iter__(self) -> Iterator[Any]:
        return iter(())

    def __getitem__(self, key: Any) -> PassiveVariable:
        return self

    def __setitem__(self, key: Any, value: Any) -> None:
        raise ValueError(f"{self!r}")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in _PASSIVE_SAME:
            return lambda *args, **kwargs: self
        if name in _PASSIVE_NAN:
            return lambda *args, **kwargs: float("nan")
        # sum, prod, any, all, tolist, ... follow NumPy for an empty array
        return getattr(self._empty(), name)

    __hash__ = None  # type: ignore[assignment]


for _op in (*_INPLACE_OPS,):
    for _form in (f"__{_op}__", f"__r{_op}__", f"__i{_op}__"):
        setattr(PassiveVariable, _form, _passive_binary(_form))
for _op in ("eq", "ne", "lt", "le", "gt", "ge", "neg", "pos", "abs", "invert"):
    setattr(PassiveVariable, f"__{_op}__", _passive_binary(f"__{_op}__"))
del _op, _form
PassiveVariable.__hash__ = None  # type: ignore[assignment]


# --------------------------------------------------------------------------------------
# Zone view at one value location
# --------------------------------------------------------------------------------------


class ZoneView:
    """A zone whose variables are returned at one value location.

    ``func(zone)`` of :meth:`~tecio.Dataset.add_variable` gets one of these when a
    *location* is given. Reading ``view["p"]`` converts the variable to that location
    with ``method`` and leaves the zone's data alone, anything else is the zone's.
    """

    __slots__ = ("_zone", "_location", "_method")

    def __init__(self, zone: Zone, location: ValueLocation, method: str) -> None:
        object.__setattr__(self, "_zone", zone)
        object.__setattr__(self, "_location", location)
        object.__setattr__(self, "_method", method)

    def _convert(self, item: Any) -> Any:
        if isinstance(item, Located):
            if self._location is ValueLocation.NODAL:
                return item.as_nodal(self._method)
            return item.as_cell_centered()
        return item

    def __getitem__(self, key: Any) -> Any:
        item = self._zone[key]
        if isinstance(item, tuple):
            return tuple(self._convert(i) for i in item)
        return self._convert(item)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._zone, name)

    def __setitem__(self, key: Any, value: Any) -> None:
        self._zone[key] = value

    def __contains__(self, name: object) -> bool:
        return name in self._zone

    def __iter__(self) -> Iterator[str]:
        return iter(self._zone)

    def __repr__(self) -> str:
        return f"{self._zone!r} at {self._location.name}"
