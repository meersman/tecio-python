(quickstart)=
# Quickstart

After {ref}`installation`, import tecio and NumPy:

```python
import numpy as np
import tecio
```

## Create a dataset

A {class}`~tecio.Dataset` holds zones and their variables in memory. Start
with an empty dataset:

```python
ds = tecio.Dataset()
```

Add a line containing samples of a sine function:

```python
x = np.linspace(0, 2 * np.pi, 100)
zone = ds.create_ordered_zone(data={"x": x, "y": np.sin(x)})
```

Access the values as NumPy arrays and write the dataset:

```python
zone["y"] = 2 * zone["y"]
ds.write("sine.szplt")
```

A dataset can also be created from an existing file:

```python
ds = tecio.Dataset("sine.szplt")
```

See {doc}`user-guide/creating` to learn about other zone types.

## Open a file

{func}`tecio.open` is the direct file interface. Use a context manager
to read a single variable without creating a Dataset:

```python
with tecio.open("sine.szplt") as reader:
    y = reader.zones[0].get_array("y")
```

Similarly, a file can be written directly:

```python
with tecio.open("line.szplt", "w") as writer:
    writer.write_ordered_zone(variables=["x", "y"], data=[x, np.sin(x)])
```

The context manager closes the file when the block exits. See
{doc}`api/readers` and {doc}`api/writers` for format-specific options.

(qs-getting-help)=
## Next steps

- {doc}`user-guide/data-model`: how zones, variables, and arrays fit together.
- {doc}`user-guide/arrays`: work with values and NumPy.
- {doc}`api/index`: signatures, attributes, and methods.
- {doc}`api/writer-examples`: complete file-oriented examples.

Python indices start at zero; see {ref}`qs-index-convention` for exceptions
at the Tecplot C and MATLAB interfaces.
