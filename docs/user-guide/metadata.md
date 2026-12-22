# Auxiliary data and reference quantities

Auxiliary data describes the dataset without introducing additional field
arrays. Tecplot stores auxiliary data as key-value strings at the dataset,
zone, or variable level. Variable auxiliary data belongs to the dataset-wide
variable name, not a particular time step.

```{figure} ../_static/dataset/metadata-ownership.svg
:alt: Dataset auxiliary data, grid and reference mappings, and variable metadata are dataset-wide. Each zone has its own auxiliary data and reference properties. The pressure variables in two zones access the same variable auxiliary-data mapping, but retain their own arrays.
:class: dark-light tecio-diagram
:width: 100%

Metadata scopes in a dataset. Grid and reference quantities are exposed
separately from ordinary auxiliary data and written using recognized Tecplot
auxiliary-data keys. Each variable name has one auxiliary-data mapping,
regardless of how many zones contain the variable.
```

The diagram shows the metadata associated with one pressure variable. Its
auxiliary data is shared across zones by name; the pressure arrays themselves
are independent unless explicitly shared. Dataset and zone auxiliary data
are separate mappings.

```python
ds.auxdata["Case"] = "Mach 4.82"
zone = ds.zones[0]
zone.auxdata["BoundaryName"] = "wall"
zone.variables["qdot"].auxdata["Description"] = "Surface heat flux"
```

Use ordinary auxiliary data for application-specific metadata and the
reference interface for quantities that have a defined meaning in Tecplot.
Units and labels are descriptive metadata, not a dimensional-analysis
system.

## Reference state

Tecplot 360 looks for the grid, for the variables that hold quantities such as
pressure, and for constants such as the ratio of specific heats in the
`Common.*` dataset auxiliary data. A dataset keeps them apart from
{attr}`~tecio.Dataset.auxdata`, in {attr}`~tecio.Dataset.reference`:

```python
ds.set_reference_variable(pressure="p")
```

A reference constant can be assigned independently:

```python
ds.set_reference_constant(pressure=101325.0)
```

A reference variable names the variable that holds a quantity
(`Common.PressureVar`), a reference constant is a value
(`Common.ReferencePressure`), and a property is a flag or setting
(`Common.Incompressible`). The `reference_` prefix is not part of a constant's
keyword. The views are read-only, and the setters take `None` to unset an item.
Variables are kept by name, so they follow renamed, reordered, or removed
variables. A file numbers its variables from 1, the shift from the 0-based
indices used here is applied on read and write.

Density is one stored reference value. It is written as `Common.ReferenceDensity`, or as
`Common.Density` when `incompressible=True`, and read back in the same way. A
file that holds both, or an incompressible file with a reference density, is
settled by fixed rules and a {class}`~tecio.ReferenceWarning` says what was
decided.

Of pressure, temperature, density, stagnation energy and Mach number a file
holds two reference variables, chosen in tiers: pressure and temperature, then
Mach number with one of those, then one of those with density or stagnation
energy, and so on. An `incompressible` dataset leaves out density and Mach number. Those
not written are named in a {class}`~tecio.ReferenceWarning`.

A zone can be marked as a boundary, with `is_boundary` and `boundary_condition`
properties kept in the zone auxiliary data:

```python
zone.set_reference_property(is_boundary=True, boundary_condition="wall")
zone.reference.property  # {"is_boundary": True, "boundary_condition": "wall"}
```

Pass `reference=False` when reading or writing to bypass reference
metadata, or `aux=False` when writing to omit auxiliary data.

A `Common.*` item of a file that is not a variable number or a value of its
type is left in {attr}`~tecio.Dataset.auxdata` as it is.

## Units and labels

{attr}`~tecio.Dataset.units` and {attr}`~tecio.Dataset.labels` map a variable
name or index to a string. They are stored as variable auxiliary data and
written with the file. Nothing converts or checks them.

```python
ds.units["p"] = "Pa"
ds.labels["p"] = "Static pressure"
```

A zone has a label too, {attr}`Zone.label <tecio.Zone.label>`, stored as the
zone auxiliary data `Label`. Plot legends use it in place of the title.

```python
ds.zones["wall"].label = "Nose tip"
```

## Nondimensionalization

{meth}`~tecio.Dataset.nondimensionalize` divides variables by a scale and
remembers it, so that {meth}`~tecio.Dataset.redimensionalize` can undo it. The
scale is stored with the variable, written to the file and read back.

```python
ds.nondimensionalize("p", by=101325.0)
```

Use `ds.redimensionalize()` to restore dimensional values. For options
including reference-state and statistical scales, see
{meth}`~tecio.Dataset.nondimensionalize`.

By default, scaling creates new arrays without modifying other datasets
that refer to the original storage. The `inplace=True` option can change
writable floating-point arrays directly; other arrays may be replaced.

The implementation associates scale information with array objects, rather than the dataset. Data that replaces
nondimensional data is dimensional, so there is nothing to scale back until it is
nondimensionalized. Datasets and copies that hold the same array agree about it,
and the scale is preserved by ordinary selections, copies, slices and file round trips. A variable that
is nondimensional in some zones and not in others cannot be scaled or written until
the zones agree. `ds.reference.nondimensional()` lists the variables
that are nondimensional, with their scale and method.

:::{warning}
Prefer the default `inplace=False`. In-place
scaling of overlapping views can modify values without updating the
nondimensional metadata of the views; the same underlying array stored
under two variable names may also be divided twice. Avoid in-place scaling in these cases.
:::

The statistics used to determine a scale are unweighted across array
entries, including repeated data in different zones. They are not physical
area-, volume-, or time-weighted statistics. Median computation may also
require a temporary array containing all participating values.
