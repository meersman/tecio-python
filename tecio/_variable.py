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

    * A variable with no data in its zone is passive, ``values`` is ``None``.
    * Variables share data by holding the same array object. Assigning the array of
      one zone to another shares it, assigning a new array or calling
      :meth:`Variable.branch` ends the sharing. Nothing else is tracked, so removing
      or reordering zones never leaves a dangling reference.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ._auxdata import AuxData
from ._constants import DataType, ValueLocation
from ._szl_write import _infer_data_type
from ._utils import public_dir

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

__all__ = ["Variable"]


def as_values(values: npt.ArrayLike) -> npt.NDArray[Any]:
    """Return *values* as an array of a type Tecplot can store.

    A supported array is returned as is, so the identity that marks shared data is
    kept. Booleans become ``uint8`` and wider unsigned integers ``int32``, the
    closest types the file formats hold.

    Raises:
        TypeError: If *values* is not numeric.
    """
    arr = np.asarray(values)
    kind = arr.dtype.kind
    if kind == "b":
        return arr.astype(np.uint8)
    if kind == "u" and arr.dtype.itemsize > 1:
        return arr.astype(np.int32)
    if kind not in "fiu":
        raise TypeError(f"Variable values must be numeric, got dtype {arr.dtype}.")
    return arr


def as_value_location(location: ValueLocation | str) -> ValueLocation:
    """Return *location* as a :class:`~tecio.ValueLocation`, from a member or name.

    Raises:
        ValueError: If *location* is not a member or name of the enum.
    """
    if isinstance(location, ValueLocation):
        return location
    try:
        return ValueLocation[str(location).upper()]
    except KeyError:
        raise ValueError(
            f"Unknown value location {location!r}; use 'NODAL' or 'CELL_CENTERED'."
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

    __slots__ = ("_name", "_values", "_location", "_zone", "_aux", "__weakref__")

    def __init__(
        self,
        name: str,
        values: npt.ArrayLike | None = None,
        *,
        value_location: ValueLocation | str | None = None,
    ) -> None:
        self._name: str = check_name(name)
        self._values: npt.NDArray[Any] | None = (
            None if values is None else as_values(values)
        )
        self._location: ValueLocation = (
            ValueLocation.NODAL
            if value_location is None
            else as_value_location(value_location)
        )
        self._zone: weakref.ReferenceType[Zone] | None = None
        self._aux: AuxData | None = None

    @classmethod
    def _passive(cls, name: str, zone: weakref.ReferenceType[Zone]) -> Variable:
        """Return a passive variable owned by *zone*, without validating *name*."""
        var = object.__new__(cls)
        var._name = name
        var._values = None
        var._location = ValueLocation.NODAL
        var._zone = zone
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
            values = copied
        var = object.__new__(type(self))
        var._name = self._name
        var._values = values
        var._location = self._location
        var._zone = zone
        var._aux = None
        return var

    def __copy__(self) -> Variable:
        """Return a copy that belongs to no zone and references the same data."""
        return Variable(self._name, self._values, value_location=self._location)

    def __deepcopy__(self, memo: dict[int, Any]) -> Variable:
        """Return a copy that belongs to no zone and owns its data."""
        values = None if self._values is None else self._values.copy()
        return Variable(self._name, values, value_location=self._location)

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
            shared = self.shared_zone
            if shared is not None:
                parts.append(f"shared(zone={shared})")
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

        Assigning ``None`` makes the variable passive. Assigning an array checks it
        against the zone and sets the value location from its size. Assigning the
        array of another zone shares it.
        """
        return self._values

    @values.setter
    def values(self, values: npt.ArrayLike | Variable | None) -> None:
        self.set_values(values)

    def set_values(
        self,
        values: npt.ArrayLike | Variable | None,
        value_location: ValueLocation | str | None = None,
    ) -> None:
        """Assign the data array, see :attr:`values`.

        Args:
            values: Data array, a variable to share data with, or ``None`` for passive.
            value_location: NODAL or CELL_CENTERED, needed only when the zone has as
                many nodes as cells.
        """
        location = None if value_location is None else as_value_location(value_location)
        zone = self.zone
        if zone is not None:
            zone._set_values(self, values, location)
            return
        if isinstance(values, Variable):
            location = location or values._location
            values = values._values
        self._values = None if values is None else as_values(values)
        if location is not None:
            self._location = location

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
        """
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
        return any(
            other is not self and other._values is self._values
            for _, other in self._peers()
        )

    def _peers(self) -> list[tuple[int, Variable]]:
        """Return ``(zone index, variable)`` for this variable in every zone."""
        zone = self.zone
        dataset = zone.dataset if zone is not None else None
        if zone is None or dataset is None or self._values is None:
            return []
        position = zone._position(self)
        return [(i, z._vars[position]) for i, z in enumerate(dataset._zones)]

    def share(self, source: Variable | Zone | int) -> None:
        """Share the data of this variable in another zone.

        Args:
            source: The variable to share, the zone holding it, or the 0-based index
                of that zone in the dataset.

        Raises:
            ValueError: If the source is passive, an index is given without a
                dataset, or the data does not fit this zone.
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
        self.set_values(other)

    def branch(self) -> None:
        """Give this variable its own copy of data shared with other zones."""
        if self.is_shared():
            assert self._values is not None  # narrowed: passive data is never shared
            self._values = self._values.copy()
