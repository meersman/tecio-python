# User guide

The in-memory {class}`~tecio.Dataset` interface represents Tecplot data as
editable NumPy arrays, organized by zone. The following chapters introduce the
data model, explain the rules that keep datasets consistent, and describe
common workflows in scientific computing and CFD.

If you are new to the package, begin with {doc}`../quickstart`. For detailed
signatures and return types, consult the {doc}`../api/dataset` reference.
The file-oriented {func}`tecio.open` API remains available for applications
that work with individual zones or variables without loading an entire dataset.

```{toctree}
:maxdepth: 2

data-model
creating
arrays
selection
sharing
metadata
io
migration
```
