"""Vectors and tensors: variables that are the components of one quantity.

A Tecplot file holds scalar variables only. A vector or tensor is a named group of
them, kept as variable auxiliary data on each component: ``VectorName``,
``VectorComponent`` (``"X"``, ``"Y"``, ``"Z"``) and ``VectorSize`` (the number of
components), or ``TensorName``, ``TensorComponent`` (``"XX"``, ``"XY"``, ...) and
``TensorSize``. The labels say which component a variable is, so a group survives
renaming and reordering its variables. The size tells a group that lost components
from a smaller one: a 3-D vector without its Z component is not a 2-D vector. Tecplot
360 keeps the items when it saves a file and ignores them otherwise.

:class:`Vector` and :class:`Tensor` are the values of a group in one zone, one array
per component. Their operations work component by component, so no ``(n, 3)`` copy of
a large field is made unless :meth:`Vector.stack` asks for one.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "TENSOR_COMPONENT",
    "TENSOR_LABELS",
    "TENSOR_NAME",
    "VECTOR_COMPONENT",
    "VECTOR_LABELS",
    "VECTOR_NAME",
    "ComponentWarning",
    "Tensor",
    "Vector",
    "find_groups",
    "rotation_matrix",
]

#: Variable auxiliary data of a vector component: the vector, the component, and the
#: number of components
VECTOR_NAME = "VectorName"
VECTOR_COMPONENT = "VectorComponent"
VECTOR_SIZE = "VectorSize"
#: Variable auxiliary data of a tensor component
TENSOR_NAME = "TensorName"
TENSOR_COMPONENT = "TensorComponent"
TENSOR_SIZE = "TensorSize"

#: Component labels of a vector, by number of components
VECTOR_LABELS: dict[int, tuple[str, ...]] = {2: ("X", "Y"), 3: ("X", "Y", "Z")}

#: Component labels of a tensor in the order a sequence of components gives them, by
#: number of components: 2-D symmetric, 2-D, 3-D symmetric (VTK's order), and 3-D
#: row by row
TENSOR_LABELS: dict[int, tuple[str, ...]] = {
    3: ("XX", "YY", "XY"),
    4: ("XX", "XY", "YX", "YY"),
    6: ("XX", "YY", "ZZ", "XY", "YZ", "XZ"),
    9: ("XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"),
}

_AXES = "XYZ"
_VECTOR_SHAPES = {frozenset(labels): labels for labels in VECTOR_LABELS.values()}
_TENSOR_SHAPES = {frozenset(labels): labels for labels in TENSOR_LABELS.values()}

#: The aux keys of each kind of group: name, component, size
KINDS: dict[str, tuple[str, str, str]] = {
    "vector": (VECTOR_NAME, VECTOR_COMPONENT, VECTOR_SIZE),
    "tensor": (TENSOR_NAME, TENSOR_COMPONENT, TENSOR_SIZE),
}
_SHAPES = {"vector": _VECTOR_SHAPES, "tensor": _TENSOR_SHAPES}


class ComponentWarning(UserWarning):
    """A vector or tensor is incomplete, so its variables are written as scalars."""


# --------------------------------------------------------------------------------------
# Groups kept as variable auxiliary data
# --------------------------------------------------------------------------------------


def component_order(kind: str, labels: Iterable[str]) -> tuple[str, ...] | None:
    """Return *labels* in component order if they make a whole vector or tensor.

    Returns:
        The labels in the order of :data:`VECTOR_LABELS` or :data:`TENSOR_LABELS`, or
        ``None`` if they are not all the components of one shape.
    """
    return _SHAPES[kind].get(frozenset(labels))


def find_groups(
    kind: str, names: Sequence[str], var_aux: Mapping[str, Mapping[str, str]]
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """Return the complete groups of *kind* among variables *names*, and the others.

    Args:
        kind: ``"vector"`` or ``"tensor"``.
        names: Variable names, in dataset order.
        var_aux: Variable auxiliary data by name.

    Returns:
        The complete groups, ``{group: variable names in component order}``, in the
        order of their first variable, and the incomplete or conflicting ones,
        ``{group: why}``.
    """
    name_key, label_key, size_key = KINDS[kind]
    found: dict[str, dict[str, list[str]]] = {}
    sizes: dict[str, set[str]] = {}
    for name in names:
        aux = var_aux.get(name)
        if not aux or name_key not in aux:
            continue
        group = aux[name_key]
        label = aux.get(label_key, "").strip().upper()
        found.setdefault(group, {}).setdefault(label, []).append(name)
        # A group written without sizes is taken as its labels make it
        if size_key in aux:
            sizes.setdefault(group, set()).add(aux[size_key].strip())
    complete: dict[str, tuple[str, ...]] = {}
    broken: dict[str, str] = {}
    for group, labels in found.items():
        doubled = [label for label, holders in labels.items() if len(holders) > 1]
        order = _SHAPES[kind].get(frozenset(labels))
        stated = sizes.get(group, set())
        have = ", ".join(sorted(labels))
        if doubled:
            broken[group] = (
                f"component {doubled[0]!r} is held by more than one variable"
            )
        elif len(stated) > 1:
            broken[group] = f"its components give sizes {sorted(stated)}"
        elif stated and stated != {str(len(labels))}:
            broken[group] = f"it has {stated.pop()} components, only {have} are here"
        elif order is None:
            broken[group] = f"components {have} are not a whole {kind}"
        else:
            complete[group] = tuple(labels[label][0] for label in order)
    return complete, broken


def partial_groups(
    names: Sequence[str], var_aux: Mapping[str, Mapping[str, str]]
) -> tuple[dict[str, tuple[str, ...]], list[str]]:
    """Return the group items to leave out of a file of variables *names*.

    A vector or tensor that the file holds only in part, or that is not whole, is
    written as plain scalars.

    Returns:
        The aux keys to leave out by variable name, and one message per group.
    """
    drop: dict[str, tuple[str, ...]] = {}
    messages: list[str] = []
    for kind, keys in KINDS.items():
        _, broken = find_groups(kind, names, var_aux)
        for group, why in broken.items():
            members = [n for n in names if var_aux.get(n, {}).get(keys[0]) == group]
            messages.append(
                f"The {kind} {group!r} is not whole in the file ({why}), its "
                f"variables {members} are written as scalars."
            )
            for member in members:
                drop[member] = keys
    return drop, messages


def group_labels(kind: str, count: int) -> tuple[str, ...]:
    """Return the labels of a *kind* group of *count* components given in sequence.

    Raises:
        ValueError: If no shape has *count* components.
    """
    table = VECTOR_LABELS if kind == "vector" else TENSOR_LABELS
    try:
        return table[count]
    except KeyError:
        counts = ", ".join(str(n) for n in table)
        raise ValueError(f"A {kind} has {counts} components, got {count}.") from None


# --------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------

Components = Sequence[npt.ArrayLike] | Mapping[str, npt.ArrayLike] | npt.NDArray[Any]


def _array(value: npt.ArrayLike) -> Any:
    """Return *value* as an array, keeping a located array as it is."""
    return value if isinstance(value, np.ndarray) else np.asarray(value)


def _real(value: Any) -> Any:
    """Return *value* as floating point if it holds integers or booleans.

    Operations work in ``float64`` for such components, so ``30000 * 30000`` in
    ``int16`` does not wrap around. A located array keeps its location.
    """
    return value.astype(np.float64) if value.dtype.kind in "biu" else value


def _check_components(kind: str, labels: Iterable[str], parts: Iterable[Any]) -> None:
    """Check that the components of a vector or tensor are values of the same points.

    Constants go with arrays of any shape.

    Raises:
        ValueError: If arrays have different shapes, or are at different value
            locations.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    locations: dict[str, Any] = {}
    for label, part in zip(labels, parts, strict=True):
        if part.ndim:
            shapes[label] = part.shape
        loc = getattr(part, "_loc", None)
        if loc is not None:
            locations[label] = loc
    if len(set(shapes.values())) > 1:
        found = ", ".join(f"{label} {shape}" for label, shape in shapes.items())
        raise ValueError(f"The {kind} components have different shapes: {found}.")
    if len(set(locations.values())) > 1:
        found = ", ".join(
            f"{label} {loc.name.lower()}" for label, loc in locations.items()
        )
        raise ValueError(
            f"The {kind} components are at different value locations: {found}."
        )


def _field_shape(parts: Iterable[Any]) -> tuple[int, ...] | None:
    """Return the shape of the arrays among *parts*, ``None`` if all are constants."""
    for part in parts:
        if np.ndim(part):
            return np.shape(part)
    return None


def _check_fields(
    shape: tuple[int, ...] | None, other: tuple[int, ...] | None, what: str
) -> None:
    """Check that two fields hold values of the same points, constants go with any.

    Raises:
        ValueError: If both are arrays of different shapes: NumPy would broadcast
            them into values of other points, ``(3, 1)`` and ``(3,)`` into
            ``(3, 3)``.
    """
    if shape is not None and other is not None and shape != other:
        raise ValueError(
            f"Cannot combine {what} of shapes {shape} and {other}, the values must be "
            "of the same points."
        )


def _check_scale(shape: tuple[int, ...] | None, scale: Any) -> None:
    """Check that *scale* is a number, or an array of one for each point of *shape*.

    Raises:
        ValueError: If it is an array of another shape.
    """
    _check_fields(
        shape, np.shape(scale) if np.ndim(scale) else None, "a field and a scale"
    )


def _hypot(parts: Sequence[Any]) -> Any:
    """Return ``sqrt(a² + b² + ...)`` of *parts* without squaring them."""
    total = np.hypot(parts[0], parts[1])
    for part in parts[2:]:
        total = np.hypot(total, part)
    return total


def _sum(terms: Iterable[Any]) -> Any:
    """Return the sum of *terms*, adding in place into the first new array."""
    total = None
    for term in terms:
        total = term if total is None else total + term
    return total


def rotation_matrix(
    angle: float,
    axis: str | Sequence[float] | None = None,
    *,
    degrees: bool = True,
) -> npt.NDArray[np.float64]:
    """Return the matrix that rotates by *angle* about *axis*, counterclockwise.

    Args:
        angle: Angle of rotation, right-handed about the axis.
        axis: ``"x"``, ``"y"``, ``"z"`` or a direction for a 3-D rotation; ``None``
            for a 2-D one.
        degrees: *angle* is in degrees, else radians.

    Returns:
        A ``2 x 2`` or ``3 x 3`` matrix, for :meth:`Vector.rotate`,
        :meth:`Tensor.rotate` and :meth:`~tecio.Dataset.rotate`.

    Raises:
        ValueError: If *axis* is not an axis name or a nonzero direction.

    Example:
        >>> tecio.rotation_matrix(90, "z") @ [1, 0, 0]
        array([0., 1., 0.])
    """
    theta = math.radians(angle) if degrees else float(angle)
    c, s = math.cos(theta), math.sin(theta)
    # Exact values at multiples of 90 degrees
    c, s = round(c, 15) + 0.0, round(s, 15) + 0.0
    if axis is None:
        return np.array([[c, -s], [s, c]])
    if isinstance(axis, str):
        try:
            direction = np.eye(3)[_AXES.index(axis.upper())]
        except ValueError:
            raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}.") from None
    else:
        direction = np.asarray(axis, dtype=np.float64)
        length = float(np.linalg.norm(direction)) if direction.shape == (3,) else 0.0
        if not length:
            raise ValueError(f"axis must be a nonzero 3-D direction, got {axis!r}.")
        direction = direction / length
    x, y, z = direction
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return c * np.eye(3) + s * cross + (1 - c) * np.outer(direction, direction)


def euler_matrix(
    sequence: str,
    angles: float | Sequence[float],
    *,
    degrees: bool = True,
) -> npt.NDArray[np.float64]:
    """Return the matrix of a sequence of rotations about the coordinate axes.

    Lowercase axes are extrinsic, about the fixed axes, in the order given:
    ``"zyx"`` turns about z, then about the fixed y, then the fixed x, which is
    ``Rx @ Ry @ Rz``. Uppercase axes are intrinsic, about the axes as the previous
    rotations left them: ``"ZYX"`` (yaw, pitch, roll) is ``Rz @ Ry @ Rx``. An
    intrinsic sequence is the extrinsic one reversed, the convention of
    ``scipy.spatial.transform.Rotation.from_euler``.

    Args:
        sequence: Axes, ``"x"``, ``"y"`` and ``"z"``, all lowercase or all uppercase.
        angles: One angle per axis, right-handed.
        degrees: *angles* are in degrees, else radians.

    Returns:
        A ``3 x 3`` rotation matrix.

    Raises:
        ValueError: If *sequence* mixes cases or has another letter, or the number
            of angles differs from the number of axes.

    Example:
        >>> r = tecio.euler_matrix("ZYX", [30, 5, 0])  # yaw 30, pitch 5
        >>> ds.rotate(r)
    """
    if not sequence or not re.fullmatch(r"[xyz]+|[XYZ]+", sequence):
        raise ValueError(
            "sequence is axes x, y and z, all lowercase (extrinsic) or all "
            f"uppercase (intrinsic), got {sequence!r}."
        )
    values = (
        [float(angles)]
        if isinstance(angles, (int, float, np.number))
        else [float(a) for a in angles]
    )
    if len(values) != len(sequence):
        raise ValueError(
            f"sequence {sequence!r} needs {len(sequence)} angles, got {len(values)}."
        )
    matrix = np.eye(3)
    for axis, angle in zip(sequence, values, strict=True):
        step = rotation_matrix(angle, axis, degrees=degrees)
        matrix = matrix @ step if axis.isupper() else step @ matrix
    return matrix


def space_rotation(
    matrix: npt.ArrayLike, axes: Sequence[int]
) -> npt.NDArray[np.float64]:
    """Return *matrix* as a rotation of 3-D space, for a grid along *axes*.

    A ``2 x 2`` matrix turns the plane of a 2-D grid, about the axis normal to it.

    Args:
        matrix: A ``2 x 2`` or ``3 x 3`` rotation matrix.
        axes: The axes of the grid, 0-based: ``(0, 1, 2)``, or two of them.

    Returns:
        The ``3 x 3`` rotation.

    Raises:
        ValueError: If *matrix* is not a rotation (orthonormal, determinant 1), or is
            ``2 x 2`` for a 3-D grid. A reflection would turn pseudovectors, such as
            vorticity, the wrong way.
    """
    r = np.asarray(matrix, dtype=np.float64)
    if r.shape not in ((2, 2), (3, 3)):
        raise ValueError(f"A rotation is a 2 x 2 or 3 x 3 matrix, got shape {r.shape}.")
    n = r.shape[0]
    if not np.allclose(r @ r.T, np.eye(n), atol=1e-9) or np.linalg.det(r) < 0:
        raise ValueError(
            "The matrix is not a rotation: it must be orthonormal with determinant 1."
        )
    if n == 3:
        return r
    if len(axes) != 2:
        raise ValueError(
            "A 2 x 2 matrix turns a 2-D grid, the grid is 3-D: give a 3 x 3 matrix."
        )
    full = np.eye(3)
    full[np.ix_(axes, axes)] = r
    return full


def plane_axes(dimension: int, grid_axes: Sequence[int]) -> tuple[int, ...]:
    """Return the axes of a vector or tensor of *dimension* on a grid along *grid_axes*.

    A 2-D vector or tensor lies in the plane of a 2-D grid, in the x-y plane of a
    3-D one.
    """
    if dimension == 3:
        return (0, 1, 2)
    return tuple(grid_axes) if len(grid_axes) == 2 else (0, 1)


#: Largest entry coupling the normal of a plane to it in a rotation that keeps the
#: plane: about 2e-7 degrees out of the plane
_PLANE_TOLERANCE = 1e-9


def restrict_rotation(
    rotation: npt.NDArray[np.float64],
    axes: Sequence[int],
    what: str,
    hint: str = "",
) -> npt.NDArray[np.float64]:
    """Return the part of a 3-D *rotation* that turns the space of *axes*.

    Args:
        rotation: A ``3 x 3`` rotation, see :func:`space_rotation`.
        axes: The axes of *what*, 0-based, all three or two.
        what: What turns, for the message: ``"the grid"``, ``"vector 'V'"``.
        hint: How to make it 3-D, for the message; ``{axis}`` is the missing axis.

    Returns:
        The rotation of those axes, ``3 x 3`` or ``2 x 2``.

    Raises:
        ValueError: If two axes are given and *rotation* does not turn about the
            third: it would take what lies in their plane out of it.
    """
    if len(axes) == 3:
        return rotation
    (normal,) = {0, 1, 2} - set(axes)
    plane = list(axes)
    # The rotation keeps the plane if it does not mix the normal with the axes of
    # the plane, and keeps the normal pointing the same way: mirrored, it would
    # mirror the plane
    coupling = np.concatenate([rotation[normal, plane], rotation[plane, normal]])
    if not np.allclose(coupling, 0, rtol=0, atol=_PLANE_TOLERANCE) or (
        rotation[normal, normal] < 0
    ):
        names = "".join(_AXES[a].lower() for a in axes)
        axis = _AXES[normal].lower()
        message = (
            f"{what[0].upper()}{what[1:]} lies in the {names} plane and turns about "
            f"{axis} only, this matrix moves the {axis} axis."
        )
        if hint:
            message += " " + hint.format(axis=axis, AXIS=axis.upper())
        raise ValueError(message)
    return rotation[np.ix_(axes, axes)]


def square_matrix(matrix: npt.ArrayLike, dimension: int) -> npt.NDArray[np.float64]:
    """Return *matrix* as a ``dimension x dimension`` array.

    Raises:
        ValueError: If it is not square of that size.
    """
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (dimension, dimension):
        raise ValueError(
            f"A {dimension}-D rotation needs a {dimension} x {dimension} matrix, got "
            f"shape {array.shape}."
        )
    return array


class Vector:
    """The components of a vector field, one array each.

    Made by :meth:`Zone.vector <tecio.Zone.vector>`, whose components are the zone's
    arrays (located arrays, no copies), or from arrays: a sequence of two or three
    components, a mapping of ``"X"``, ``"Y"``, ``"Z"`` to them, or one array with the
    components along its last axis. Arithmetic with another vector, or with a number
    or an array of numbers for each point, gives a new vector. Assign one to a zone
    with :meth:`Zone.set_vector <tecio.Zone.set_vector>`. The components are arrays of
    one shape and value location, or constants, which :meth:`stack` repeats.
    Operations with another vector, a tensor or an array of scales need arrays of the
    same shape: values of the same points. Operations on integer components work in
    ``float64``.

    Example:
        >>> vel = zone.vector("Velocity")
        >>> zone["speed"] = vel.magnitude()
        >>> zone.set_vector("Velocity", vel.rotate(tecio.rotation_matrix(30, "z")))
    """

    __slots__ = ("_components",)
    # NumPy arrays defer to the reflected operators, ``array * vector`` scales the
    # components instead of making an array of objects
    __array_ufunc__ = None

    def __init__(self, components: Components) -> None:
        if isinstance(components, Vector):
            parts: list[Any] = list(components._components)
        elif isinstance(components, Mapping):
            labels = {str(k).upper(): v for k, v in components.items()}
            order = component_order("vector", labels)
            if order is None:
                raise ValueError(
                    f"Vector components are X, Y and Z or X and Y, got {list(labels)}."
                )
            parts = [labels[label] for label in order]
        elif isinstance(components, np.ndarray):
            if components.ndim == 0:
                raise ValueError("A vector needs its components, got a number.")
            parts = [components[..., i] for i in range(components.shape[-1])]
        else:
            parts = list(components)
        labels = group_labels("vector", len(parts))
        self._components: tuple[Any, ...] = tuple(_array(part) for part in parts)
        _check_components("vector", labels, self._components)

    # -- Components --------------------------------------------------------------------

    @property
    def dimension(self) -> int:
        """Number of components, 2 or 3."""
        return len(self._components)

    @property
    def labels(self) -> tuple[str, ...]:
        """Component labels, ``("X", "Y")`` or ``("X", "Y", "Z")``."""
        return VECTOR_LABELS[self.dimension]

    @property
    def components(self) -> tuple[Any, ...]:
        """The component arrays, in X, Y, Z order."""
        return self._components

    def __len__(self) -> int:
        return self.dimension

    def __iter__(self) -> Iterator[Any]:
        return iter(self._components)

    def __getitem__(self, key: int | str) -> Any:
        """Return a component by index or label (``"X"``, ``"Y"``, ``"Z"``).

        Raises:
            KeyError: If a label is not one of this vector.
        """
        if isinstance(key, str):
            try:
                return self._components[self.labels.index(key.upper())]
            except ValueError:
                raise KeyError(key) from None
        return self._components[key]

    def __repr__(self) -> str:
        shapes = {np.shape(c) for c in self._components}
        shape = shapes.pop() if len(shapes) == 1 else "mixed"
        return f"Vector({self.dimension} components, shape {shape})"

    def _reals(self) -> tuple[Any, ...]:
        """Return the components for an operation, integers as ``float64``."""
        return tuple(_real(c) for c in self._components)

    def stack(self) -> npt.NDArray[Any]:
        """Return the components as one array, components along the last axis.

        This copies the data: an ``(n, 3)`` array of a field of *n* values.

        Returns:
            NDArray: The stacked components.
        """
        parts = self._components
        out = np.empty((*(self._shape or ()), len(parts)), dtype=np.result_type(*parts))
        for i, part in enumerate(parts):
            out[..., i] = np.asarray(part)
        return out

    @property
    def _shape(self) -> tuple[int, ...] | None:
        """Shape of the component arrays, ``None`` if all components are constants."""
        return _field_shape(self._components)

    # -- Operations --------------------------------------------------------------------

    def _other(self, other: Any) -> Vector:
        """Return *other* as a vector of this dimension.

        Raises:
            ValueError: If it has another number of components, or its arrays another
                shape.
        """
        vector = other if isinstance(other, Vector) else Vector(other)
        if vector.dimension != self.dimension:
            raise ValueError(
                f"A {self.dimension}-D vector cannot be combined with a "
                f"{vector.dimension}-D one."
            )
        _check_fields(self._shape, vector._shape, "vectors")
        return vector

    def magnitude(self) -> Any:
        """Return the length of the vector at each point.

        Computed as :func:`numpy.hypot` does, without squaring the components, so
        it neither overflows nor underflows where the length itself does not:
        ``float32`` components of ``3e20`` give ``4.2e20``, not ``inf``.

        Returns:
            The magnitude, an array like the components.
        """
        return _hypot(self._reals())

    def normalized(self) -> Vector:
        """Return the unit vector in the same direction, zero where the length is zero.

        Returns:
            Vector: The unit vector.
        """
        length = self.magnitude()
        safe = np.where(length == 0, 1, length)
        return Vector([np.where(length == 0, 0, c / safe) for c in self._reals()])

    def dot(self, other: Vector | Components) -> Any:
        """Return the dot product with another vector, at each point.

        Args:
            other: A vector, or components: a direction such as ``(1, 0, 0)`` works.

        Returns:
            The dot product, an array like the components.
        """
        vector = self._other(other)
        return _sum(a * b for a, b in zip(self._reals(), vector._reals(), strict=True))

    def cross(self, other: Vector | Components) -> Any:
        """Return the cross product with another vector.

        Args:
            other: A vector or components.

        Returns:
            A :class:`Vector` for 3-D vectors; for 2-D vectors the Z component of the
            product, an array.
        """
        vector = self._other(other)
        a, b = self._reals(), vector._reals()
        if self.dimension == 2:
            return a[0] * b[1] - a[1] * b[0]
        return Vector([
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ])

    def outer(self, other: Vector | Components) -> Tensor:
        """Return the outer product ``a ⊗ b``, the tensor of ``a_i * b_j``.

        Returns:
            Tensor: The full (not symmetric) tensor.
        """
        vector = self._other(other)
        n = self.dimension
        a, b = self._reals(), vector._reals()
        return Tensor({
            _AXES[i] + _AXES[j]: a[i] * b[j] for i in range(n) for j in range(n)
        })

    def rotate(self, matrix: npt.ArrayLike) -> Vector:
        """Return the vector rotated by *matrix*, ``R @ v`` at each point.

        Args:
            matrix: A ``2 x 2`` or ``3 x 3`` rotation matrix, see
                :func:`~tecio.rotation_matrix`.

        Returns:
            Vector: The rotated vector.
        """
        r = square_matrix(matrix, self.dimension)
        parts = self._reals()
        return Vector([
            _sum(r[i, j] * c for j, c in enumerate(parts) if r[i, j])
            if r[i].any()
            else parts[i] * 0
            for i in range(self.dimension)
        ])

    def __add__(self, other: Vector) -> Vector:
        vector = self._other(other)
        return Vector([
            a + b for a, b in zip(self._reals(), vector._reals(), strict=True)
        ])

    def __sub__(self, other: Vector) -> Vector:
        vector = self._other(other)
        return Vector([
            a - b for a, b in zip(self._reals(), vector._reals(), strict=True)
        ])

    def __neg__(self) -> Vector:
        return Vector([-c for c in self._reals()])

    def __mul__(self, scale: Any) -> Vector:
        if isinstance(scale, (Vector, Tensor)):
            return NotImplemented
        _check_scale(self._shape, scale)
        return Vector([c * scale for c in self._reals()])

    __rmul__ = __mul__

    def __truediv__(self, scale: Any) -> Vector:
        if isinstance(scale, (Vector, Tensor)):
            return NotImplemented
        _check_scale(self._shape, scale)
        return Vector([c / scale for c in self._reals()])


class Tensor:
    """The components of a second-order tensor field, one array each.

    Made by :meth:`Zone.tensor <tecio.Zone.tensor>` or from arrays: a mapping of labels
    (``"XX"``, ``"XY"``, ...) to components, a sequence in the order of
    :data:`TENSOR_LABELS` (3 or 6 components for a symmetric 2-D or 3-D tensor, 4 or
    9 for a full one), or one array with the matrix in its last two axes. A symmetric
    tensor keeps only its upper components, ``tensor["YX"]`` is ``tensor["XY"]``. The
    components are arrays of one shape and value location, or constants. Operations
    with another tensor, a vector or an array of scales need arrays of the same shape.
    Operations on integer components work in ``float64``.

    Example:
        >>> stress = zone.tensor("Stress")
        >>> zone["von_mises"] = stress.von_mises()
        >>> traction = stress.dot(normal)
    """

    __slots__ = ("_parts",)
    # NumPy arrays defer to the reflected operators, ``array * vector`` scales the
    # components instead of making an array of objects
    __array_ufunc__ = None

    def __init__(
        self, components: Sequence[npt.ArrayLike] | Mapping[str, npt.ArrayLike] | Any
    ) -> None:
        parts: dict[str, Any]
        if isinstance(components, Tensor):
            parts = dict(components._parts)
        elif isinstance(components, Mapping):
            parts = {str(k).upper(): v for k, v in components.items()}
        elif (
            isinstance(components, np.ndarray)
            and components.ndim >= 2
            and (components.shape[-1] == components.shape[-2] in (2, 3))
        ):
            n = components.shape[-1]
            parts = {
                _AXES[i] + _AXES[j]: components[..., i, j]
                for i in range(n)
                for j in range(n)
            }
        else:
            values = list(components)
            labels: tuple[str, ...] = group_labels("tensor", len(values))
            parts = dict(zip(labels, values, strict=True))
        order = component_order("tensor", parts)
        if order is None:
            raise ValueError(
                f"Tensor components {sorted(parts)} are not a whole tensor, see "
                "tecio.TENSOR_LABELS."
            )
        self._parts: dict[str, Any] = {label: _array(parts[label]) for label in order}
        _check_components("tensor", self._parts, self._parts.values())

    # -- Components --------------------------------------------------------------------

    @property
    def labels(self) -> tuple[str, ...]:
        """Component labels, in the order of :data:`TENSOR_LABELS`."""
        return tuple(self._parts)

    @property
    def components(self) -> tuple[Any, ...]:
        """The component arrays, in the order of :attr:`labels`."""
        return tuple(self._parts.values())

    @property
    def dimension(self) -> int:
        """2 or 3."""
        return 3 if "ZZ" in self._parts else 2

    @property
    def symmetric(self) -> bool:
        """Whether only the upper components are kept."""
        return "YX" not in self._parts

    def __len__(self) -> int:
        return len(self._parts)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._parts.values())

    def __getitem__(self, key: str | tuple[int, int]) -> Any:
        """Return a component by label (``"XY"``) or by row and column (``(0, 1)``).

        Raises:
            KeyError: If a label is not one of this tensor.
        """
        if isinstance(key, tuple):
            i, j = key
            return self._raw(i, j)
        label = key.upper()
        if label in self._parts:
            return self._parts[label]
        if self.symmetric and label[::-1] in self._parts:
            return self._parts[label[::-1]]
        raise KeyError(key)

    def _raw(self, i: int, j: int) -> Any:
        """Return component ``T[i, j]`` as it is held."""
        label = _AXES[i] + _AXES[j]
        return self._parts[label] if label in self._parts else self._parts[label[::-1]]

    def _at(self, i: int, j: int) -> Any:
        """Return component ``T[i, j]`` for an operation, integers as ``float64``."""
        return _real(self._raw(i, j))

    def _reals(self) -> dict[str, Any]:
        """Return the components by label for an operation, integers as ``float64``."""
        return {label: _real(value) for label, value in self._parts.items()}

    def __repr__(self) -> str:
        kind = "symmetric " if self.symmetric else ""
        return f"Tensor({self.dimension}-D {kind}, {len(self)} components)"

    def stack(self) -> npt.NDArray[Any]:
        """Return the full matrix at each point, in the last two axes (a copy).

        Returns:
            NDArray: Array of shape ``(..., d, d)``.
        """
        n = self.dimension
        out = np.empty(
            (*(self._shape or ()), n, n), dtype=np.result_type(*self._parts.values())
        )
        for i in range(n):
            for j in range(n):
                out[..., i, j] = np.asarray(self._raw(i, j))
        return out

    @property
    def _shape(self) -> tuple[int, ...] | None:
        """Shape of the component arrays, ``None`` if all components are constants."""
        return _field_shape(self._parts.values())

    def _same(self, other: Any) -> Tensor:
        """Return *other* as a tensor of this dimension.

        Raises:
            ValueError: If its dimension differs, or its arrays have another shape.
        """
        tensor = other if isinstance(other, Tensor) else Tensor(other)
        if tensor.dimension != self.dimension:
            raise ValueError(
                f"A {self.dimension}-D tensor cannot be combined with a "
                f"{tensor.dimension}-D one."
            )
        _check_fields(self._shape, tensor._shape, "tensors")
        return tensor

    def _full(self, value: Any) -> Tensor:
        """Return a tensor of this dimension from ``value(i, j)``, symmetric if able."""
        n = self.dimension
        return Tensor({
            _AXES[i] + _AXES[j]: value(i, j) for i in range(n) for j in range(n)
        })

    # -- Operations --------------------------------------------------------------------

    def trace(self) -> Any:
        """Return the sum of the diagonal components.

        Returns:
            The trace, an array like the components.
        """
        return _sum(self._at(i, i) for i in range(self.dimension))

    def transpose(self) -> Tensor:
        """Return the transposed tensor.

        Returns:
            Tensor: Itself if symmetric, else the tensor of ``T_ji``.
        """
        if self.symmetric:
            return Tensor(self)
        return self._full(lambda i, j: self._raw(j, i))

    @property
    def T(self) -> Tensor:  # noqa: N802 - the matrix notation
        """The transposed tensor, see :meth:`transpose`."""
        return self.transpose()

    def symmetric_part(self) -> Tensor:
        """Return ``(T + Tᵀ) / 2``, kept as a symmetric tensor.

        Returns:
            Tensor: The symmetric part.
        """
        if self.symmetric:
            return Tensor(self)
        labels = TENSOR_LABELS[3 if self.dimension == 2 else 6]
        parts = self._reals()
        return Tensor({
            label: (
                parts[label]
                if label[0] == label[1]
                else (parts[label] + parts[label[::-1]]) / 2
            )
            for label in labels
        })

    def antisymmetric_part(self) -> Tensor:
        """Return ``(T - Tᵀ) / 2``, a full tensor with a zero diagonal.

        Returns:
            Tensor: The antisymmetric part.
        """
        return self._full(lambda i, j: (self._at(i, j) - self._at(j, i)) / 2)

    def deviatoric(self) -> Tensor:
        """Return the tensor less its mean normal component, ``T - tr(T) I / d``.

        Returns:
            Tensor: The deviatoric part, symmetric if this tensor is.
        """
        mean = self.trace() / self.dimension
        parts = {
            label: value - mean if label[0] == label[1] else value
            for label, value in self._reals().items()
        }
        return Tensor(parts)

    def determinant(self) -> Any:
        """Return the determinant at each point.

        Returns:
            The determinant, an array like the components.
        """
        t = self._at
        if self.dimension == 2:
            return t(0, 0) * t(1, 1) - t(0, 1) * t(1, 0)
        return (
            t(0, 0) * (t(1, 1) * t(2, 2) - t(1, 2) * t(2, 1))
            - t(0, 1) * (t(1, 0) * t(2, 2) - t(1, 2) * t(2, 0))
            + t(0, 2) * (t(1, 0) * t(2, 1) - t(1, 1) * t(2, 0))
        )

    def invariants(self) -> tuple[Any, ...]:
        """Return the principal invariants ``I1``, ``I2`` and, in 3-D, ``I3``.

        ``I1`` is the trace, ``I2 = (tr(T)² - tr(T·T)) / 2``, ``I3`` the determinant.

        Returns:
            tuple: The invariants, arrays like the components.
        """
        first = self.trace()
        n = self.dimension
        square = _sum(
            self._at(i, j) * self._at(j, i) for i in range(n) for j in range(n)
        )
        second = (first * first - square) / 2
        if n == 2:
            return first, second
        return first, second, self.determinant()

    def dot(self, other: Vector | Tensor | Components) -> Vector | Tensor:
        """Return ``T · v`` for a vector, or the matrix product ``T · S`` for a tensor.

        Args:
            other: A :class:`Vector` (or its components), or a :class:`Tensor`.

        Returns:
            A :class:`Vector` or a :class:`Tensor`.

        Raises:
            ValueError: If the dimensions differ.
        """
        n = self.dimension
        if isinstance(other, Tensor):
            tensor = self._same(other)
            return self._full(
                lambda i, j: _sum(self._at(i, k) * tensor._at(k, j) for k in range(n))
            )
        vector = other if isinstance(other, Vector) else Vector(other)
        if vector.dimension != n:
            raise ValueError(
                f"A {n}-D tensor cannot act on a {vector.dimension}-D vector."
            )
        _check_fields(self._shape, vector._shape, "a tensor and a vector")
        parts = vector._reals()
        return Vector([
            _sum(self._at(i, j) * parts[j] for j in range(n)) for i in range(n)
        ])

    def double_dot(self, other: Tensor | Any) -> Any:
        """Return the double contraction ``T : S``, the sum of ``T_ij * S_ij``.

        Returns:
            The contraction, an array like the components.
        """
        tensor = self._same(other)
        n = self.dimension
        return _sum(
            self._at(i, j) * tensor._at(i, j) for i in range(n) for j in range(n)
        )

    def norm(self) -> Any:
        """Return the Frobenius norm, ``sqrt(T : T)``.

        Computed as :func:`numpy.hypot` does, see :meth:`Vector.magnitude`.

        Returns:
            The norm, an array like the components.
        """
        n = self.dimension
        return _hypot([self._at(i, j) for i in range(n) for j in range(n)])

    def von_mises(self) -> Any:
        """Return the von Mises equivalent of a 3-D stress, ``sqrt(3/2 s : s)``.

        *s* is the deviatoric part of the symmetric part of the tensor.

        Returns:
            The equivalent stress, an array like the components.

        Raises:
            ValueError: If the tensor is 2-D, where it depends on the plane condition.
        """
        if self.dimension != 3:
            raise ValueError(
                "von_mises() needs a 3-D tensor; for plane stress or plane strain add "
                "the ZZ component the condition gives."
            )
        return math.sqrt(1.5) * self.symmetric_part().deviatoric().norm()

    def eigenvalues(self) -> npt.NDArray[Any]:
        """Return the principal values of a symmetric tensor, in ascending order.

        This stacks the components, a ``(n, d, d)`` copy of a field of *n* values.

        Returns:
            NDArray: Array of shape ``(..., d)``.

        Raises:
            ValueError: If the tensor is not symmetric; use :meth:`symmetric_part`.
        """
        if not self.symmetric:
            raise ValueError(
                "eigenvalues() needs a symmetric tensor, use symmetric_part() first."
            )
        return np.linalg.eigvalsh(self.stack())

    def rotate(self, matrix: npt.ArrayLike) -> Tensor:
        """Return the tensor in rotated axes, ``R · T · Rᵀ`` at each point.

        Args:
            matrix: A ``2 x 2`` or ``3 x 3`` rotation matrix, see
                :func:`~tecio.rotation_matrix`.

        Returns:
            Tensor: The rotated tensor, symmetric if this one is.
        """
        r = square_matrix(matrix, self.dimension)
        n = self.dimension

        def entry(i: int, j: int) -> Any:
            terms = [
                (r[i, k] * r[j, m]) * self._at(k, m)
                for k in range(n)
                for m in range(n)
                if r[i, k] * r[j, m]
            ]
            return _sum(terms) if terms else self._at(0, 0) * 0

        return Tensor({
            label: entry(_AXES.index(label[0]), _AXES.index(label[1]))
            for label in self.labels
        })

    def __add__(self, other: Tensor) -> Tensor:
        tensor = self._same(other)
        if self.symmetric and tensor.symmetric:
            other_parts = tensor._reals()
            return Tensor({k: v + other_parts[k] for k, v in self._reals().items()})
        return self._full(lambda i, j: self._at(i, j) + tensor._at(i, j))

    def __sub__(self, other: Tensor) -> Tensor:
        return self + (-self._same(other))

    def __neg__(self) -> Tensor:
        return Tensor({k: -v for k, v in self._reals().items()})

    def __mul__(self, scale: Any) -> Tensor:
        if isinstance(scale, (Vector, Tensor)):
            return NotImplemented
        _check_scale(self._shape, scale)
        return Tensor({k: v * scale for k, v in self._reals().items()})

    __rmul__ = __mul__

    def __truediv__(self, scale: Any) -> Tensor:
        if isinstance(scale, (Vector, Tensor)):
            return NotImplemented
        _check_scale(self._shape, scale)
        return Tensor({k: v / scale for k, v in self._reals().items()})


# --------------------------------------------------------------------------------------
# Groups found by name
# --------------------------------------------------------------------------------------

_SEPARATORS = "_-. "
# How a component label joins the name of its group, in order of trust: with a
# separator after or before ("Velocity_X", "X Velocity"), then without one ("Vx",
# "xvel")
_FORMS = (
    r"^(?P<base>.*?[^_\-. ])(?P<sep>[_\-. ]+)(?P<label>{labels})$",
    r"^(?P<label>{labels})(?P<sep>[_\-. ]+)(?P<base>[^_\-. ].*)$",
    r"^(?P<base>.*[^_\-. ])(?P<sep>)(?P<label>{labels})$",
    r"^(?P<label>{labels})(?P<sep>)(?P<base>[^_\-. ].*)$",
)
# A unit at the end of a name, "p [Pa]" or "x (m)"
_UNIT = re.compile(r"\s*[\[(][^\[\]()]*[\])]\s*$")


def strip_unit(name: str) -> str:
    """Return *name* without a unit in brackets at its end, stripped."""
    return _UNIT.sub("", name).strip()


def name_candidates(
    kind: str, names: Sequence[str]
) -> list[tuple[str, dict[str, str]]]:
    """Return the groups that variable *names* make by name, most trusted first.

    A group is variables whose names differ in a component label only, joined to
    the rest of the name in one way: ``Velocity_X``, ``X Velocity``, ``Vx`` or
    ``xvel``, for every component of a 2-D or 3-D vector (or tensor). Labels match
    in any case, a unit in brackets at the end of a name is left out.

    Returns:
        ``(group name, {label: variable})`` of each complete group, by the order of
        :data:`_FORMS` then of the first variable. A variable can be in several.
    """
    width = 1 if kind == "vector" else 2
    labels = "|".join(
        sorted({"".join(t) for t in itertools.product("xyz", repeat=width)})
    )
    found: list[tuple[str, dict[str, str]]] = []
    for pattern in _FORMS:
        regex = re.compile(pattern.format(labels=labels), re.IGNORECASE)
        groups: dict[tuple[str, str], tuple[str, dict[str, list[str]]]] = {}
        for name in names:
            match = regex.match(strip_unit(name))
            if match is None:
                continue
            base, sep = match["base"], match["sep"]
            key = (base.lower(), sep)
            entry = groups.setdefault(key, (base.strip(_SEPARATORS), {}))
            entry[1].setdefault(match["label"].upper(), []).append(name)
        for group, by_label in groups.values():
            if any(len(held) > 1 for held in by_label.values()):
                continue
            if component_order(kind, by_label) is None:
                continue
            found.append((group, {label: held[0] for label, held in by_label.items()}))
    return found
