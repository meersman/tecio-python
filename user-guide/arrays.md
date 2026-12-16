# Variables and array operations

Within a zone, data access and metadata access are intentionally separate.
The same variable name may have different value locations or data types in
different zones. The location of a particular array determines its shape.

| Expression | Returns |
|---|---|
| `ds.variable_names` | Dataset-wide ordered variable names |
| `ds.zones[0].variables["p"]` | A {class}`~tecio.Variable` object |
| `ds.zones[0]["p"]` | A {class}`~tecio.Located` array, or {class}`~tecio.PassiveVariable` |
| `ds.zones[0].get_array("p")` | The stored NumPy array, or `None` |
| `ds.zones[0].variables["p"].values` | The stored NumPy array, or `None` |

```python
zone = ds.zones[0]
x, y = zone[["x", "y"]]
pressure = zone.variables["p"]
pressure.value_location
pressure.data_type
pressure.is_passive()
```

Both value location and passive state are properties of an individual
zone's variable, not of its name in the dataset.

## Located arrays and passive variables

`zone["p"]` is a {class}`~tecio.Located` array, an ndarray subclass that retains its
value location. Arithmetic keeps the location and assigning the result back
keeps it too. Operations involving located arrays of different value locations are rejected; convert them to a common location first. Plain NumPy arrays do not carry location information. Slices, masks and reductions give plain
arrays and numbers.

Supported elementwise operations retaining shape and order, such as
arithmetic and `np.sqrt`, preserve the location. Transformations
that reorder, reshape or select entries (for example, `.T`, `reshape`,
`ravel`, `np.sort`, and slicing) generally produce plain NumPy arrays.

Common in-place operations on located arrays are guarded. Mutation of
the owner's data emits a {class}`~tecio.SharingWarning`; later sharing
zones expose read-only views. Some NumPy output arguments and previously
acquired raw arrays or plain views can bypass warnings. Treat these
guards as a convenience, not as a guarantee against mutation.

Located arrays from different zones can participate in arithmetic if
their shapes and locations agree. This makes operations on successive
solutions of the same mesh straightforward, but does not check spatial
alignment; that is the caller's responsibility.

For a zone with cell-centered pressure and nodal velocity:

```python
zone["p_nodal"] = zone["p"].as_nodal()
zone["u_cell"] = zone["u"].as_cell_centered()
zone["p_idw"] = zone["p"].as_nodal(method="inverse_distance")
```

{meth}`~tecio.Located.as_nodal` averages the cells around each node by default,
or weights them by the inverse of the distance between the node and the cell
center. Ordered, finite-element, FEMIXED and polytope zones are all supported.


The conversions use local averages or distance weights, not a conservative
finite-volume remapping. In particular, an average of nodal values is
not in general a volume-integrated cell average. Use an appropriate
numerical method when conservation or a particular interpolation order
is required.

A variable without data in a zone returns a {class}`~tecio.PassiveVariable`
from bracket access. It represents an empty field rather than a field of
zeros. Supported arithmetic propagates passive status, and methods such as
`max()` and `mean()` return NaN for passive data; `sum()` returns zero.

```python
peak = np.nanmax([z["p"].max() for z in ds.zones])
zone["q_new"] = zone["a"] + zone["b"]  # passive if a or b is passive
```

A variable that is already active will not be made passive by assigning
a passive result; use `zone.set_passive(name)` when that is the intended
change. Check `variable.is_passive()` explicitly when your calculation
requires actual values.

## Adding computed variables

{meth}`~tecio.Dataset.add_variable` adds a variable to the zones in one call,
from `values` or from `func`. It never overwrites data, and all results are planned before assignment. Callbacks should return a
result without mutating the input zone.

```python
ds.add_variable("speed", lambda z: np.hypot(z["u"], z["v"]))  # func(zone)
ds.add_variable("t0", 300.0)  # a number, float32
ds.add_variable("id", list(range(ds.num_zones)), dtype="int32")
ds.add_variable(
    "dynamic_pressure",
    func=lambda z: 0.5 * z["rho"] * (z["u"] ** 2 + z["v"] ** 2),
    location="cell",
    zones=["wing"],
)
```

With `location`, the zone given to `func` converts the variables it reads to
that location. Division by zero involving located arrays can optionally be clamped with
{func}`~tecio.ignore_divide_by_zero`, or `ignore_divide_by_zero=True`:

```python
with tecio.ignore_divide_by_zero():
    for zone in ds.zones:
        zone["q"] = zone["p"] / zone["rho"]
```

The clamping option replaces zero divided by zero with zero and nonzero
divided by zero with a signed finite limit for the result's dtype. This
differs from NumPy's default IEEE behavior and is not a physical treatment
of singularities. Use it only when appropriate for the calculation.

## Replacing data and computing statistics

NumPy supplies the numerical operations. To convert pressure from psf to
psi, for example, test the passive state and replace each participating
zone's array:

```python
for zone in ds.zones:
    if not zone.variables["p"].is_passive():
        zone["p"] = zone["p"] / 144.0
ds.units["p"] = "psi"
```

This may break sharing of the pressure arrays. It deliberately does not
change unrelated arrays or infer a new unit from the operation.

Statistics can be evaluated zone by zone, without allocating a concatenated
array. For example, the largest heat flux across active zones is

```python
maxima = [
    np.nanmax(zone["qdot"])
    for zone in ds.zones
    if not zone.variables["qdot"].is_passive()
]
maximum = np.nanmax(maxima) if maxima else np.nan
```

The dataset does not have a universal spatial or time axis. Stack arrays
with NumPy only when their shapes, locations, ordering and physical meaning
are compatible. A spatial mean over an uneven mesh usually requires area
or volume weights, not just an arithmetic mean.
