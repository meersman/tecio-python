"""Reference state of a dataset: the quantities Tecplot 360 looks for in a file.

``ds.reference`` and ``zone.reference`` hold read-only views of three kinds of items,
set through ``ds.set_reference_variable``, ``ds.set_reference_constant``,
``ds.set_reference_property`` and ``zone.set_reference_property``:

* ``variable``: variables that hold a quantity, written as ``Common.*Var``.
* ``constant``: numbers such as the free-stream pressure, written as ``Common.*``.
* ``property``: flags and settings such as ``incompressible``.

This module holds the item tables, the rules that keep the items consistent, and the
views. The state itself lives on the dataset and the zone.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ._dataset import Dataset
    from ._zone import Zone

__all__ = ["ReferenceWarning"]


class ReferenceWarning(UserWarning):
    """A reference item is inconsistent, inferred, or left out of the file."""


# Reference variables, keyword to the dataset auxiliary data name of the variable
REFERENCE_VARIABLES: dict[str, str] = {
    "u": "Common.UVar",
    "v": "Common.VVar",
    "w": "Common.WVar",
    "c": "Common.CVar",
    "pressure": "Common.PressureVar",
    "temperature": "Common.TemperatureVar",
    "density": "Common.DensityVar",
    "stagnation_energy": "Common.StagnationEnergyVar",
    "mach_number": "Common.MachNumberVar",
    "specific_heat": "Common.SpecificHeatVar",
    "gas_constant": "Common.GasConstantVar",
    "gamma": "Common.GammaVar",
    "viscosity": "Common.ViscosityVar",
    "conductivity": "Common.ConductivityVar",
    "turbulent_kinetic_energy": "Common.TurbulentKineticEnergyVar",
    "turbulent_dissipation_rate": "Common.TurbulentDissipationRateVar",
    "turbulent_frequency": "Common.TurbulentFrequencyVar",
    "turbulent_viscosity": "Common.TurbulentViscosityVar",
    "turbulent_dynamic_viscosity": "Common.TurbulentDynamicViscosityVar",
}
VARIABLE_INFO: dict[str, str] = {
    "u": "vector component, X velocity",
    "v": "vector component, Y velocity",
    "w": "vector component, Z velocity",
    "c": "variable assigned to Common.CVar",
    "pressure": "static pressure",
    "temperature": "static temperature",
    "density": "density",
    "stagnation_energy": "stagnation energy",
    "mach_number": "Mach number",
    "specific_heat": "specific heat",
    "gas_constant": "gas constant",
    "gamma": "ratio of specific heats",
    "viscosity": "viscosity",
    "conductivity": "thermal conductivity",
    "turbulent_kinetic_energy": "turbulent kinetic energy",
    "turbulent_dissipation_rate": "turbulent dissipation rate",
    "turbulent_frequency": "turbulent frequency",
    "turbulent_viscosity": "turbulent viscosity",
    "turbulent_dynamic_viscosity": "turbulent dynamic viscosity",
}

# Reference constants, keyword to the auxiliary data name and a description.
# ``density`` is written as ReferenceDensity, or as Density when incompressible.
CONSTANTS: dict[str, tuple[str, str]] = {
    "pressure": ("Common.ReferencePressure", "reference pressure"),
    "temperature": ("Common.ReferenceTemperature", "reference temperature"),
    "density": ("Common.ReferenceDensity", "reference density, or the density"),
    "speed_of_sound": ("Common.ReferenceSpeedOfSound", "reference speed of sound"),
    "mach_number": ("Common.ReferenceMachNumber", "reference Mach number"),
    "u": ("Common.ReferenceU", "reference X velocity"),
    "v": ("Common.ReferenceV", "reference Y velocity"),
    "w": ("Common.ReferenceW", "reference Z velocity (tecio extension)"),
    "angle_of_attack": ("Common.AngleOfAttack", "angle of attack"),
    "gamma": ("Common.Gamma", "ratio of specific heats"),
    "gas_constant": ("Common.GasConstant", "gas constant"),
    "specific_heat": ("Common.SpecificHeat", "specific heat"),
    "viscosity": ("Common.Viscosity", "viscosity"),
    "conductivity": ("Common.Conductivity", "thermal conductivity"),
}
DENSITY_INCOMPRESSIBLE = "Common.Density"
DENSITY_REFERENCE = CONSTANTS["density"][0]

# Dataset properties, keyword to auxiliary data name, type and description
PROPERTIES: dict[str, tuple[str, type, str]] = {
    "incompressible": ("Common.Incompressible", bool, "the flow is incompressible"),
    "axisymmetric": ("Common.Axisymmetric", bool, "axisymmetric dataset"),
    "axis_of_symmetry": (
        "Common.AxisOfSymmetryVarAssignment",
        str,
        "axis of symmetry, 'X' or 'Y'",
    ),
    "axis_value": ("Common.AxisValue", float, "value on the other axis"),
    "vector_vars_are_velocity": (
        "Common.VectorVarsAreVelocity",
        bool,
        "the u, v, w variables are velocity",
    ),
    "transient_zone_visibility": (
        "Common.TransientZoneVisibility",
        str,
        "zone visibility of transient data",
    ),
}
ZONE_PROPERTIES: dict[str, tuple[str, type, str]] = {
    "is_boundary": ("Common.IsBoundaryZone", bool, "the zone is a boundary"),
    "boundary_condition": ("Common.BoundaryCondition", str, "boundary condition"),
}
BOUNDARY_CONDITIONS = (
    "Interzone",
    "Inflow",
    "Outflow",
    "Wall",
    "Slip Wall",
    "Symmetry",
    "Extrapolated",
)

# Variables and constants that only exist for compressible flow
COMPRESSIBLE_CONSTANTS = ("mach_number", "speed_of_sound")
COMPRESSIBLE_VARIABLES = ("density", "mach_number")
# The variables of which two are written, in order of preference within a tier
TWO_OF_FIVE = ("pressure", "temperature", "density", "stagnation_energy", "mach_number")

# Variable aux items that hold the normalized state of a variable
NONDIM_SCALE = "NondimScale"
NONDIM_METHOD = "NondimMethod"

# Names of the keys of the aux data that a dataset reads and writes itself
CONSTANT_AUX: dict[str, str] = {name: key for key, (name, _) in CONSTANTS.items()}
PROPERTY_AUX: dict[str, str] = {name: key for key, (name, _, _) in PROPERTIES.items()}
ZONE_PROPERTY_AUX: dict[str, str] = {
    name: key for key, (name, _, _) in ZONE_PROPERTIES.items()
}

ReferenceValue = float | bool | str

_TRUE = frozenset({"yes", "y", "true", "t", "on", "1"})
_FALSE = frozenset({"no", "n", "false", "f", "off", "0"})


def parse_value(kind: type, text: str) -> ReferenceValue | None:
    """Return an item read from a file as *kind*, ``None`` if it is malformed."""
    if kind is str:
        return text
    word = text.strip().lower()
    if kind is bool:
        return True if word in _TRUE else False if word in _FALSE else None
    try:
        return float(word)
    except ValueError:
        return None


def format_value(value: ReferenceValue) -> str:
    """Return an item as the string a file holds."""
    if isinstance(value, bool):
        return "Y" if value else "N"
    return value if isinstance(value, str) else repr(value)


def coerce_value(keyword: str, kind: type, value: object) -> ReferenceValue:
    """Return *value* as the type of item *keyword*.

    Raises:
        TypeError: If *value* is not of that type.
    """
    if kind is bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        parsed = parse_value(bool, value) if isinstance(value, str) else None
        if parsed is not None:
            return parsed
    elif kind is float:
        numbers = (int, float, np.integer, np.floating)
        if isinstance(value, numbers) and not isinstance(value, bool):
            return float(value)
    elif isinstance(value, str):
        return value
    raise TypeError(f"{keyword} must be a {kind.__name__}, got {value!r}")


def boundary_condition(text: str) -> str:
    """Return *text* as the name of a boundary condition, in any case.

    Raises:
        ValueError: If it is not one of :data:`BOUNDARY_CONDITIONS`.
    """
    key = " ".join(str(text).split()).lower()
    for name in BOUNDARY_CONDITIONS:
        if name.lower() == key:
            return name
    raise ValueError(
        f"Unknown boundary condition {text!r}. Available: {list(BOUNDARY_CONDITIONS)}"
    )


# --------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------


def has_compressible(
    variables: Mapping[str, str], constants: Mapping[str, float]
) -> bool:
    """Return whether an item that only exists for compressible flow is set."""
    return any(k in constants for k in COMPRESSIBLE_CONSTANTS) or any(
        k in variables for k in COMPRESSIBLE_VARIABLES
    )


def warn_incompressible(
    variables: Mapping[str, str],
    constants: Mapping[str, float],
    properties: Mapping[str, ReferenceValue],
    stacklevel: int,
) -> None:
    """Warn if the flow is incompressible and a compressible-only item is set."""
    if properties.get("incompressible") is True and has_compressible(
        variables, constants
    ):
        items = [f"constant {k!r}" for k in COMPRESSIBLE_CONSTANTS if k in constants]
        items += [f"variable {k!r}" for k in COMPRESSIBLE_VARIABLES if k in variables]
        warnings.warn(
            "incompressible is True, but items for compressible flow are set: "
            + ", ".join(items)
            + ". The constants are written as they are, the variables are left out "
            "of the file.",
            ReferenceWarning,
            stacklevel=stacklevel,
        )


def plan_variables(
    variables: Mapping[str, str],
    incompressible: bool | None,
    names: Mapping[str, Any] | frozenset[str] | set[str] | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Work out which reference variables a file holds.

    Of pressure, temperature, density, stagnation_energy and mach_number a file
    holds two, chosen in tiers: pressure and temperature; Mach number and the one of
    pressure or temperature; pressure or temperature and another one, density
    before stagnation_energy; Mach number and another one, density first; density
    and stagnation_energy. With the flow incompressible, density and mach_number do
    not count.

    Args:
        variables: Reference variable keyword to variable name.
        incompressible: The incompressible property, if set.
        names: The variables that are written, all of them by default.

    Returns:
        The reference variables written, and the reason for each one left out.
    """
    written: dict[str, str] = {}
    dropped: dict[str, str] = {}
    present = {
        k: n
        for k, n in variables.items()
        if k in REFERENCE_VARIABLES and (names is None or n in names)
    }
    candidates = [k for k in TWO_OF_FIVE if k in present]
    for key in list(candidates):
        if incompressible is True and key in COMPRESSIBLE_VARIABLES:
            candidates.remove(key)
            dropped[key] = "incompressible"
    chosen = _choose_two(set(candidates))
    for key in candidates:
        if key not in chosen:
            dropped[key] = "only two of five"
    for key, name in present.items():
        if key not in dropped:
            written[key] = name
    return written, dropped


def _choose_two(have: set[str]) -> set[str]:
    """Return the two of the five quantities to write, fewer if fewer are set."""
    if len(have) <= 2:
        return have
    pressure_or_temperature = [k for k in ("pressure", "temperature") if k in have]
    if "pressure" in have and "temperature" in have:
        return {"pressure", "temperature"}
    if "mach_number" in have and pressure_or_temperature:
        return {"mach_number", pressure_or_temperature[0]}
    for other in ("density", "stagnation_energy"):
        if pressure_or_temperature and other in have:
            return {pressure_or_temperature[0], other}
    for other in ("density", "stagnation_energy"):
        if "mach_number" in have and other in have:
            return {"mach_number", other}
    return {"density", "stagnation_energy"} & have


def read_rules(
    variables: Mapping[str, str],
    constants: dict[str, float],
    properties: dict[str, ReferenceValue],
    density: float | None,
    reference_density: float | None,
    stacklevel: int = 2,
) -> None:
    """Settle the density and incompressible items read from a file.

    *constants* and *properties* hold the items of the dataset after the ones of the
    file were added, and are updated here.

    Args:
        variables: Reference variables of the dataset.
        constants: Reference constants, without density.
        properties: Dataset properties.
        density: ``Common.Density`` of the file, if any.
        reference_density: ``Common.ReferenceDensity`` of the file, if any.
        stacklevel: Frame the warnings are attributed to.
    """
    incompressible = properties.get("incompressible")
    if incompressible is not None and not isinstance(incompressible, bool):
        incompressible = None
    compressible = has_compressible(variables, constants)

    def warn(message: str) -> None:
        warnings.warn(message, ReferenceWarning, stacklevel=stacklevel + 1)

    value: float | None = None
    if incompressible is not None:
        keep, other = (
            (density, reference_density)
            if incompressible
            else (reference_density, density)
        )
        keep_name, other_name = (
            ("Common.Density", "Common.ReferenceDensity")
            if incompressible
            else ("Common.ReferenceDensity", "Common.Density")
        )
        if keep is not None:
            value = keep
            if other is not None:
                warn(f"{other_name} is ignored, incompressible is {incompressible}.")
        elif other is not None:
            value = other
            warn(
                f"{other_name} is read as the density, incompressible is "
                f"{incompressible}."
            )
    elif compressible:
        incompressible = False
        if reference_density is not None:
            value = reference_density
            if density is not None:
                warn("Common.Density is ignored, the flow is compressible.")
        elif density is not None:
            value = density
            warn("Common.Density is read as the reference density.")
    elif density is not None and reference_density is not None:
        incompressible = False
        value = reference_density
        warn(
            "Both Common.Density and Common.ReferenceDensity are set, taking the "
            "flow as compressible and keeping the reference density."
        )
    elif density is not None or reference_density is not None:
        incompressible = density is not None
        value = density if density is not None else reference_density

    if incompressible is not None:
        properties.setdefault("incompressible", incompressible)
    if value is not None:
        constants.setdefault("density", value)
    warn_incompressible(variables, constants, properties, stacklevel + 1)


# --------------------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------------------


class ReferenceView(Mapping[str, Any]):
    """A read-only view of the reference items of one kind.

    Set them with the setter named in the error of a write.
    """

    __slots__ = ("_read", "_setter", "_kind")

    def __init__(
        self, read: Callable[[], dict[str, Any]], kind: str, setter: str
    ) -> None:
        self._read = read
        self._kind = kind
        self._setter = setter

    def __getitem__(self, key: str) -> Any:
        return self._read()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._read())

    def __len__(self) -> int:
        return len(self._read())

    def _refuse(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError(
            f"Reference {self._kind}s are read-only, set them with {self._setter}(...)."
        )

    __setitem__ = __delitem__ = update = pop = popitem = clear = setdefault = _refuse

    def __repr__(self) -> str:
        return repr(self._read())


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines.extend(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )
    return "\n".join(lines)


class DatasetReference:
    """The reference state of a dataset, read-only. Set it with the dataset's setters.

    Attributes:
        variable: Mapping of keyword to the variable that holds the quantity.
        constant: Mapping of keyword to the number.
        property: Mapping of keyword to the flag or setting.

    The setters are :meth:`~tecio.Dataset.set_reference_variable`,
    :meth:`~tecio.Dataset.set_reference_constant` and
    :meth:`~tecio.Dataset.set_reference_property`. ``repr`` shows everything that is
    set and how it is written, :meth:`available` lists what can still be set.
    """

    __slots__ = ("_dataset", "variable", "constant", "property")

    def __init__(self, dataset: Dataset) -> None:
        self._dataset = dataset
        self.variable = ReferenceView(
            lambda: {
                k: dataset._ref_vars[k]
                for k in REFERENCE_VARIABLES
                if k in dataset._ref_vars
            },
            "variable",
            "set_reference_variable",
        )
        self.constant = ReferenceView(
            lambda: {
                k: dataset._ref_consts[k] for k in CONSTANTS if k in dataset._ref_consts
            },
            "constant",
            "set_reference_constant",
        )
        self.property = ReferenceView(
            lambda: {
                k: dataset._ref_props[k] for k in PROPERTIES if k in dataset._ref_props
            },
            "property",
            "set_reference_property",
        )

    def normalized(self) -> dict[str, tuple[float, str]]:
        """Return the variables that are normalized, with their scale and method.

        The state belongs to the data, so a variable counts only if it is
        normalized in every zone that has data for it.
        """
        return self._dataset._nondim

    def nondimensional(self) -> dict[str, tuple[float, str]]:
        """Deprecated name of :meth:`normalized`, to be removed in a future release.

        Returns:
            What :meth:`normalized` returns.
        """
        warnings.warn(
            "reference.nondimensional() is renamed normalized(); the old name will be "
            "removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.normalized()

    def available(self) -> dict[str, dict[str, str]]:
        """Return the items that are not set, with a one-line description each.

        Returns:
            ``{"variable": {...}, "constant": {...}, "property": {...}}``, each
            mapping a keyword to its description.
        """
        ds = self._dataset
        return {
            "variable": {
                k: d for k, d in VARIABLE_INFO.items() if k not in ds._ref_vars
            },
            "constant": {
                k: d for k, (_, d) in CONSTANTS.items() if k not in ds._ref_consts
            },
            "property": {
                k: d for k, (_, _, d) in PROPERTIES.items() if k not in ds._ref_props
            },
        }

    def __repr__(self) -> str:
        ds = self._dataset
        incompressible = ds._ref_props.get("incompressible")
        written, dropped = plan_variables(
            dict(self.variable),
            incompressible if isinstance(incompressible, bool) else None,
        )
        parts: list[str] = []
        if self.variable:
            rows = []
            for key, name in self.variable.items():
                status = (
                    "written" if key in written else f"not written ({dropped[key]})"
                )
                rows.append([key, name, REFERENCE_VARIABLES[key], status])
            parts.append(
                "variable\n" + _table(["key", "variable", "written as", "status"], rows)
            )
        if self.constant:
            rows = [
                [key, repr(value), self._constant_name(key)]
                for key, value in self.constant.items()
            ]
            parts.append("constant\n" + _table(["key", "value", "written as"], rows))
        if self.property:
            rows = [
                [key, repr(value), PROPERTIES[key][0]]
                for key, value in self.property.items()
            ]
            parts.append("property\n" + _table(["key", "value", "written as"], rows))
        if ds._nondim:
            rows = [
                [name, repr(scale), method]
                for name, (scale, method) in ds._nondim.items()
            ]
            parts.append("normalized\n" + _table(["variable", "scale", "method"], rows))
        return "\n\n".join(parts) if parts else "No reference items set."

    def _constant_name(self, key: str) -> str:
        if key == "density" and self._dataset._ref_props.get("incompressible") is True:
            return DENSITY_INCOMPRESSIBLE
        return CONSTANTS[key][0]


class ZoneReference:
    """The reference properties of a zone, read-only.

    Set them with :meth:`~tecio.Zone.set_reference_property`.

    Attributes:
        property: Mapping of ``is_boundary`` and ``boundary_condition`` to their
            values, for those that are set.
    """

    __slots__ = ("_zone", "property")

    def __init__(self, zone: Zone) -> None:
        self._zone = zone
        self.property = ReferenceView(
            lambda: {
                k: zone._ref_props[k] for k in ZONE_PROPERTIES if k in zone._ref_props
            },
            "property",
            "set_reference_property",
        )

    def available(self) -> dict[str, dict[str, str]]:
        """Return the properties that are not set, with a one-line description each."""
        zone = self._zone
        return {
            "property": {
                k: d
                for k, (_, _, d) in ZONE_PROPERTIES.items()
                if k not in zone._ref_props
            }
        }

    def __repr__(self) -> str:
        if not self.property:
            return "No reference properties set."
        rows = [
            [key, repr(value), ZONE_PROPERTIES[key][0]]
            for key, value in self.property.items()
        ]
        return "property\n" + _table(["key", "value", "written as"], rows)
