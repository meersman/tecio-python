# Auxiliary data and reference quantities

Auxiliary data describes the dataset without introducing additional field
arrays. Tecplot stores auxiliary data as key-value strings at the dataset,
zone, or variable level. Variable auxiliary data belongs to the dataset-wide
variable name, not a particular time step.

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
ds.set_grid(x="X", y="Y", z="Z")
ds.set_reference_variable(pressure="p", u="U", v="V", w="W")  # names or indices
ds.set_reference_constant(gamma=1.4, pressure=101325.0, density=1.2)
ds.set_reference_property(incompressible=False)

ds.grid  # ("X", "Y", "Z")
ds.reference.variable  # {"u": "U", "v": "V", "w": "W", "pressure": "p"}
ds.reference.constant  # {"gamma": 1.4, "pressure": 101325.0, "density": 1.2}
ds.reference.property  # {"incompressible": False}
ds.reference.available()  # every keyword that can be set
ds.reference  # a table of what is set and how it is written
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

```python
ds = tecio.Dataset("flow.plt", reference=False)  # leave Common.* items unread
ds.write("out.plt", reference=False)  # do not write them
ds.write("out.plt", aux=False)  # no dataset, zone or variable auxiliary data
```

A `Common.*` item of a file that is not a variable number or a value of its
type is left in {attr}`~tecio.Dataset.auxdata` as it is.

## Units and labels

{attr}`~tecio.Dataset.units` and {attr}`~tecio.Dataset.labels` map a variable
name or index to a string. They are stored as variable auxiliary data and
written with the file. Nothing converts or checks them.

```python
ds.units["p"] = "Pa"
ds.units.update({"x": "m", 3: "K"})
ds.labels["p"] = "Static pressure"
ds.units  # a table with the dynamic text string, &(AUXVAR[n]:Units)
```

## Nondimensionalization

{meth}`~tecio.Dataset.nondimensionalize` divides variables by a scale and
remembers it, so that {meth}`~tecio.Dataset.redimensionalize` can undo it. The
scale is stored with the variable, written to the file and read back.

```python
ds.set_reference_variable(pressure="p", u="U", v="V")
ds.set_reference_constant(pressure=101325.0, u=100.0)
ds.nondimensionalize()  # the reference variables, by the reference constants
ds.nondimensionalize(["T"], by="max")  # min, max, mean or median over all zones
ds.nondimensionalize("rho", by=1.2)  # a number
ds.redimensionalize()
```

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
Prefer the default `inplace=False` in this release candidate. In-place
scaling of overlapping views can modify values without updating the
nondimensional metadata of the views; the same underlying array stored
under two variable names may also be divided twice. Avoid in-place scaling
until these cases are resolved.
:::

The statistics used to determine a scale are unweighted across array
entries, including repeated data in different zones. They are not physical
area-, volume-, or time-weighted statistics. Median computation may also
require a temporary array containing all participating values.
