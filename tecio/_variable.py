"""In-memory variable of a :class:`~tecio.Zone`.

A :class:`Variable` is the mutable counterpart of
:class:`~tecio.TecplotVariableReader`: one variable's data within one zone. It exposes
the same properties (``name``, ``values``, ``value_location``, ``data_type``,
``is_passive()``, ``shared_zone``) so code written against a reader also works on a
:class:`~tecio.Dataset`.

Parent-child relationships::

    variable.zone  # Zone | None
    variable.dataset  # Dataset | None

Passive and shared variables:

    * A variable with no data in its zone is passive, ``values`` is ``None``. Only
      :meth:`Variable.set_passive` makes an active variable passive, ``None`` is not
      accepted as data.
    * Variables share data by holding the same array object. Assigning the array of
      one zone to another shares it, assigning a new array or calling
      :meth:`Variable.branch` ends the sharing. Nothing else is tracked, so removing
      or reordering zones never leaves a dangling reference. :attr:`Variable.sharing`
      works out who shares with whom on demand.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._auxdata import AuxData
from ._constants import DataType, ValueLocation
from ._containers import ZoneList
from ._located import PassiveVariable
from ._nondim import carry_state
from ._szl_write import _infer_data_type
from ._utils import public_dir
from ._validate import check_format, check_precision, file_precision, finish
from ._writer import integer_range_problem

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

__all__ = ["Sharing", "Variable"]

NONE_MESSAGE = (
    "None is not accepted as data. Use set_passive() to make a variable passive."
)


def _cast(arr: npt.NDArray[Any], dtype: np.dtype[Any]) -> npt.NDArray[Any]:
    """Return *arr* as *dtype*, refusing an integer value that would wrap around.

    Raises:
        ValueError: If an integer array holds a value that *dtype* cannot hold.
    """
    if arr.dtype.kind in "iu" and dtype.kind in "iu" and arr.size:
        info = np.iinfo(dtype)
        if not np.can_cast(arr.dtype, dtype, "safe"):
            low, high = int(arr.min()), int(arr.max())
            if low < info.min or high > info.max:
                raise ValueError(
                    f"Integers from {low} to {high} do not fit {dtype.name} "
                    f"({info.min} to {info.max}) and would be stored as other "
                    "numbers. Use a smaller range, or float64 (exact up to 2**53)."
                )
    return arr.astype(dtype)


def as_values(
    values: npt.ArrayLike, dtype: npt.DTypeLike | None = None
) -> npt.NDArray[Any]:
    """Return *values* as an array of a type Tecplot can store.

    A supported array is returned as is, so the identity that marks shared data is
    kept. Booleans become ``uint8`` and wider unsigned integers ``int32``, the
    closest types the file formats hold. An integer cast, to *dtype* or from
    unsigned, is refused if a value would wrap around. A Python number becomes ``float32``, or
    *dtype* if given, and *dtype* casts other values too.

    Raises:
        TypeError: If *values* is not numeric.
        ValueError: If an integer value does not fit the integer type it becomes.
    """
    if isinstance(values, (int, float)) and not isinstance(values, bool):
        return _cast(
            np.asarray(values), np.dtype(np.float32 if dtype is None else dtype)
        )
    arr = np.asarray(values)
    if dtype is not None and arr.dtype != np.dtype(dtype):
        arr = _cast(arr, np.dtype(dtype))
    kind = arr.dtype.kind
    if kind == "b":
        return arr.astype(np.uint8)
    if kind == "u" and arr.dtype.itemsize > 1:
        return _cast(arr, np.dtype(np.int32))
    if kind not in "fiu":
        raise TypeError(f"Variable values must be numeric, got dtype {arr.dtype}.")
    return arr


_LOCATION_ALIASES = {
    "NODE": "NODAL",
    "CELL": "CELL_CENTERED",
    "CELLCENTERED": "CELL_CENTERED",
    "CELL CENTERED": "CELL_CENTERED",
}


def as_value_location(location: ValueLocation | str) -> ValueLocation:
    """Return *location* as a :class:`~tecio.ValueLocation`, from a member or name.

    The names ``"node"`` and ``"cell"`` are accepted too, in any case.

    Raises:
        ValueError: If *location* is not a member or name of the enum.
    """
    if isinstance(location, ValueLocation):
        return location
    name = str(location).upper()
    try:
        return ValueLocation[_LOCATION_ALIASES.get(name, name)]
    except KeyError:
        raise ValueError(
            f"Unknown value location {location!r}; use 'nodal' or 'cell'."
        ) from None


def check_name(name: object) -> str:
    """Return *name* if it is a valid variable name.

    Raises:
        TypeError: If *name* is not a non-empty string.
    """
    if not isinstance(name, str) or not name:
        raise TypeError(f"Variable names must be non-empty strings, got {name!r}")
    return name


class Variable:
    """One variable's data within a zone.

    Variables are normally created through a zone, which keeps every zone of the
    dataset consistent::

        zone["p"] = p  # create or replace
        zone.add_variable("q", q, value_location="CELL_CENTERED")
        zone.variables["p"]  # Variable

    Args:
        name: Variable name.
        values: Data array, or ``None`` for a passive variable.
        value_location: NODAL or CELL_CENTERED. Inferred from the zone when the
            variable is attached to one, defaults to NODAL otherwise.
    """

    __slots__ = ("_name", "_data", "_location", "_zone", "_aux", "__weakref__")

    def __init__(
        self,
        name: str,
        values: npt.ArrayLike | None = None,
        *,
        value_location: ValueLocation | str | None = None,
    ) -> None:
        self._name: str = check_name(name)
        self._zone: weakref.ReferenceType[Zone] | None = None
        self._data: npt.NDArray[Any] | None = (
            None if values is None else as_values(values)
        )
        self._location: ValueLocation = (
            ValueLocation.NODAL
            if value_location is None
            else as_value_location(value_location)
        )
        self._aux: AuxData | None = None

    @property
    def _values(self) -> npt.NDArray[Any] | None:
        """The stored array, ``None`` if passive."""
        return self._data

    @_values.setter
    def _values(self, values: npt.NDArray[Any] | None) -> None:
        # The dataset keeps track of which zones hold the same array
        old = self._data
        self._data = values
        ref = self._zone
        zone = ref() if ref is not None else None
        dataset = zone.dataset if zone is not None else None
        if dataset is not None and old is not values:
            dataset._share_move(self, old, values)

    @classmethod
    def _passive(cls, name: str, zone: weakref.ReferenceType[Zone]) -> Variable:
        """Return a passive variable owned by *zone*, without validating *name*."""
        var = object.__new__(cls)
        var._name = name
        var._zone = zone
        var._data = None
        var._location = ValueLocation.NODAL
        var._aux = None
        return var

    def _copy_to(
        self, zone: weakref.ReferenceType[Zone], memo: dict[int, Any] | None
    ) -> Variable:
        """Return a copy owned by *zone*.

        The data array is referenced, or copied once per distinct array when *memo* is
        given, so variables sharing an array still share the copy.
        """
        values = self._values
        if values is not None and memo is not None:
            copied = memo.get(id(values))
            if copied is None:
                copied = memo[id(values)] = values.copy()
                carry_state(values, copied)
            values = copied
        var = object.__new__(type(self))
        var._name = self._name
        var._zone = zone
        var._data = values
        var._location = self._location
        var._aux = None
        return var

    def __copy__(self) -> Variable:
        """Return a copy that belongs to no zone and references the same data."""
        var = Variable(self._name, self._values, value_location=self._location)
        carry_state(self._values, var._values)
        return var

    def __deepcopy__(self, memo: dict[int, Any]) -> Variable:
        """Return a copy that belongs to no zone and owns its data."""
        values = None if self._values is None else self._values.copy()
        var = Variable(self._name, values, value_location=self._location)
        carry_state(self._values, var._values)
        return var

    def __dir__(self) -> list[str]:  # pragma: no cover
        """List only the public attributes and methods.

        Returns:
            list[str]: Names of the public attributes and methods, and the dunder names.
        """
        return public_dir(self)

    def __repr__(self) -> str:  # pragma: no cover
        parts = [repr(self._name)]
        values = self._values
        if values is None:
            parts.append("passive")
        else:
            members = self._sharing_zones()
            if members:
                shared = self.shared_zone
                if shared is not None:
                    parts.append(f"shared(source zone {shared})")
                else:
                    others = [str(z.zone_index) for z in members[1:]]
                    parts.append(f"shared(also zones {', '.join(others)})")
            parts.append(f"dtype={self.data_type.name}")
            parts.append(f"shape={values.shape}")
            if self._location is ValueLocation.CELL_CENTERED:
                parts.append("CELL_CENTERED")
        return f"{type(self).__name__}({', '.join(parts)})"

    # -- Parents -----------------------------------------------------------------------

    @property
    def zone(self) -> Zone | None:
        """Zone holding this variable, or ``None``."""
        ref = self._zone
        return ref() if ref is not None else None

    @property
    def dataset(self) -> Dataset | None:
        """Dataset holding this variable's zone, or ``None``."""
        zone = self.zone
        return zone.dataset if zone is not None else None

    @property
    def var_index(self) -> int | None:
        """0-based index of this variable in its zone, or ``None`` without a zone."""
        zone = self.zone
        return zone._position(self) if zone is not None else None

    # -- Metadata ----------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Variable name. Assigning renames the variable in every zone."""
        return self._name

    @name.setter
    def name(self, name: str) -> None:
        zone = self.zone
        if zone is None:
            self._name = check_name(name)
        else:
            zone._rename_variable(self, name)

    @property
    def auxdata(self) -> AuxData:
        """Variable-level auxiliary data, shared by this variable in every zone."""
        zone = self.zone
        if zone is not None:
            return zone._var_auxdata(self._name)
        if self._aux is None:
            self._aux = AuxData()
        return self._aux

    @property
    def value_location(self) -> ValueLocation:
        """NODAL or CELL_CENTERED."""
        return self._location

    @property
    def data_type(self) -> DataType:
        """Stored data type, from the array dtype. DOUBLE for a passive variable."""
        values = self._values
        return DataType.DOUBLE if values is None else _infer_data_type(values.dtype)

    @property
    def shape(self) -> tuple[int, ...] | None:
        """Shape of the data array, or ``None`` if passive."""
        values = self._values
        return None if values is None else values.shape

    @property
    def num_values(self) -> int:
        """Number of stored values, 0 for a passive variable."""
        values = self._values
        return 0 if values is None else values.size

    def is_passive(self) -> bool:
        """Return True if this variable has no data in this zone."""
        return self._values is None

    def is_enabled(self) -> bool:
        """Return True unless the variable is passive."""
        return self._values is not None

    # -- Data --------------------------------------------------------------------------

    @property
    def values(self) -> npt.NDArray[Any] | None:
        """Data array, or ``None`` if passive.

        Assigning an array checks it against the zone and sets the value location
        from its size. Assigning the array of another zone shares it, and replacing
        shared data ends the sharing of this zone. ``None`` is not accepted, use
        :meth:`set_passive`. The array has the shape the zone gives it, see
        :attr:`Zone.shape`. Changing its shape or type in place is not supported,
        :meth:`validate` finds it.

        Raises:
            RuntimeError: If the zone is not initialized.
        """
        self._check_access()
        return self._values

    def _check_access(self) -> None:
        """Raise if this variable holds data that its zone cannot shape yet."""
        zone = self.zone
        if zone is not None and self._values is not None:
            zone._require_initialized()

    @values.setter
    def values(self, values: npt.ArrayLike | Variable) -> None:
        self.set_values(values)

    def set_values(
        self,
        values: npt.ArrayLike | Variable,
        value_location: ValueLocation | str | None = None,
    ) -> None:
        """Assign the data array, see :attr:`values`.

        Args:
            values: Data array, or a variable to share data with.
            value_location: NODAL or CELL_CENTERED, needed only when the zone has as
                many nodes as cells.

        Raises:
            TypeError: If *values* is ``None``, use :meth:`set_passive`.
            ValueError: If *values* is passive and the variable has data, or the
                variable is a component of a vector or tensor and the location would
                differ from the other components', see :meth:`Zone.set_vector
                <tecio.Zone.set_vector>`.
        """
        if values is None:
            raise TypeError(NONE_MESSAGE)
        location = None if value_location is None else as_value_location(value_location)
        zone = self.zone
        if zone is not None:
            zone._set_values(self, values, location)
            return
        if isinstance(values, Variable):
            location = location or values._location
            source: npt.ArrayLike | None = values._values
        elif isinstance(values, PassiveVariable):
            source = None
        else:
            source = values
        if source is None:
            if self._values is not None:
                raise ValueError("Use set_passive() to make a variable passive.")
            return
        self._values = as_values(source)
        if location is not None:
            self._location = location

    def set_passive(self) -> None:
        """Make this variable passive: it has no data in its zone from now on.

        Zones that share the data keep it. A variable that is passive already is
        left as it is.
        """
        self._values = None

    def get_values(
        self, value_range: tuple[int | None, int | None] = (None, None)
    ) -> npt.NDArray[Any] | None:
        """Return the data array, or a flat part of it.

        Args:
            value_range: 1-based ``(start, end)``, half-open, counted in Fortran
                order. ``(None, None)`` returns all values in their stored shape.

        Returns:
            The data array, or ``None`` if the variable is passive.

        Raises:
            ValueError: If only one of ``start``/``end`` is given, or the range is
                not within the stored values.
            RuntimeError: If the zone is not initialized.
        """
        self._check_access()
        values = self._values
        if values is None or value_range == (None, None):
            return values
        start, end = value_range
        if start is None or end is None:
            raise ValueError("Both start and end indices must be specified")
        if not 1 <= start <= end <= values.size:
            raise ValueError(
                f"Invalid value range ({start}, {end}) for {values.size} values"
            )
        return values.ravel(order="F")[start - 1 : end - 1]

    # -- Sharing -----------------------------------------------------------------------

    @property
    def shared_zone(self) -> int | None:
        """0-based index of the first earlier zone holding the same data, else None.

        ``None`` means this zone writes the data and later zones share it.
        """
        for index, other in self._peers():
            if other is self:
                return None
            if other._values is self._values:
                return index
        return None

    def is_shared(self) -> bool:
        """Return True if another zone of the dataset holds the same data array."""
        dataset = self._share_dataset()
        return dataset is not None and dataset._share_group(self) is not None

    def _peers(self) -> list[tuple[int, Variable]]:
        """Return ``(zone index, variable)`` for this variable in every zone."""
        zone = self.zone
        dataset = zone.dataset if zone is not None else None
        if zone is None or dataset is None or self._values is None:
            return []
        position = zone._position(self)
        return [(i, z._vars[position]) for i, z in enumerate(dataset._zones)]

    @property
    def sharing(self) -> Sharing:
        """The zones that hold the same data array as this variable.

        Empty and false when the data is not shared. Worked out when asked, from
        the arrays of the dataset's zones.
        """
        return Sharing(self._sharing_zones())

    def _sharing_zones(self) -> list[Zone]:
        """Return the zones holding this variable's array, in order, if it is shared."""
        dataset = self._share_dataset()
        return [] if dataset is None else dataset._share_zones(self)

    def _share_dataset(self) -> Dataset | None:
        """Return the dataset of this variable's zone if it has data, else ``None``."""
        ref = self._zone
        zone = ref() if ref is not None else None
        return zone.dataset if zone is not None and self._data is not None else None

    def validate(
        self,
        raise_errors: bool = True,
        *,
        format: str | None = None,  # noqa: A002
        precision: DataType | str | None = None,
    ) -> list[str]:
        """Check that the data of this variable is consistent with its zone.

        The array must have the shape that the zone gives to its value location, and
        a numeric type. Arrays can change behind the zone's back, for instance by an
        in-place ``resize``, this finds it. A variable in a zone that is not
        initialized is left to the zone, and a passive one has nothing to check.

        Args:
            raise_errors: Raise one ``ValueError`` that lists every problem. If
                false, return the problems instead.
            format: ``"plt"``, ``"szplt"`` or ``"dat"``, to also check that the data
                can be stored exactly in that format. Integers outside the range of
                their stored type are a problem.
            precision: Storage precision of PLT and DAT files, ``"single"`` or
                ``"double"``. By default the narrowest that holds the
                variable exactly, as :meth:`Dataset.write` chooses it.

        Returns:
            The problems found, an empty list if there are none.

        Raises:
            ValueError: If there are problems and *raise_errors* is true, or *format*
                is not a Tecplot format.
        """
        fmt, kind = check_format(format), check_precision(precision)
        if kind is None:
            values = self._values
            dtypes = [values.dtype] if isinstance(values, np.ndarray) else []
            kind = file_precision(dtypes, fmt)
        return finish(self._problems(fmt, kind), raise_errors)

    def _problems(self, fmt: str | None, precision: DataType) -> list[str]:
        """Return what is wrong with the data of this variable."""
        values = self._values
        zone = self.zone
        if values is None or (zone is not None and not zone.is_initialized):
            return []
        where = f"Variable {self._name!r}"
        if zone is not None:
            where += f" of zone {zone._title!r}"
        if not isinstance(values, np.ndarray) or values.dtype.kind not in "biuf":
            return [f"{where} holds {type(values).__name__} data that is not numeric."]
        problems = []
        if zone is not None:
            expected = zone._expected_shape(self._location)
            if values.shape != expected:
                problems.append(
                    f"{where} holds {self._location.name} data of shape "
                    f"{values.shape}, the zone needs {expected}. The array was "
                    "changed after it was assigned, assign it again."
                )
        if fmt is not None:
            stored = precision if fmt == "plt" else self.data_type
            problem = integer_range_problem(values, stored, self._name)
            if problem is not None:
                problems.append(problem)
        return problems

    def share(self, source: Variable | Zone | int) -> None:
        """Share the data of this variable in another zone.

        Args:
            source: The variable to share, the zone holding it, or the 0-based index
                of that zone in the dataset.

        Raises:
            ValueError: If the source is passive or in a zone that is not
                initialized, an index is given without a dataset, or the data does
                not fit this zone. Zones sharing a variable need the same dimensions.
        """
        if isinstance(source, Variable):
            other = source
        else:
            if isinstance(source, int):
                dataset = self.dataset
                if dataset is None:
                    raise ValueError(
                        "A zone index needs a variable that belongs to a dataset."
                    )
                source = dataset.zones[source]
            other = source.variables[self._name]
        if other._values is None:
            raise ValueError(f"Variable {self._name!r} is passive in the source zone.")
        origin = other.zone
        if origin is not None and not origin.is_initialized:
            raise ValueError(
                f"Variable {self._name!r} cannot be shared from zone "
                f"{origin.title!r}: it is not initialized, so its dimensions are "
                "unknown."
            )
        self.set_values(other)

    def branch(self) -> None:
        """Give this variable its own copy of data shared with other zones."""
        if self.is_shared():
            assert self._values is not None  # narrowed: passive data is never shared
            copied = self._values.copy()
            carry_state(self._values, copied)
            self._values = copied


class Sharing:
    """The zones that share one array of data or connectivity.

    Read from :attr:`Variable.sharing` and :attr:`~tecio.Zone.connectivity_sharing`. It
    is empty, and false, when nothing is shared.

    Example:
        >>> sharing = ds.zones[1].variables["x"].sharing
        >>> sharing.source.title
        'wing'
        >>> [zone.title for zone in sharing.zones]
        ['wing', 'tail', 'fin']
    """

    __slots__ = ("_zones",)

    def __init__(self, zones: list[Zone]) -> None:
        self._zones = zones

    @property
    def source(self) -> Zone | None:
        """The first zone holding the array, which owns it, ``None`` if not shared."""
        return self._zones[0] if self._zones else None

    @property
    def zones(self) -> ZoneList[Zone]:
        """Every zone holding the array, the source first, empty if not shared."""
        return ZoneList(self._zones)

    def __bool__(self) -> bool:
        return bool(self._zones)

    def __len__(self) -> int:
        return len(self._zones)

    def __repr__(self) -> str:
        if not self._zones:
            return "Sharing(not shared)"
        titles = [repr(z.title) for z in self._zones]
        return f"Sharing(source {titles[0]}, also {', '.join(titles[1:])})"
