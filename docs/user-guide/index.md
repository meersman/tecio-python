# User guide

The in-memory {class}`~tecio.Dataset` interface represents Tecplot data as
editable NumPy arrays, organized by zone. The following chapters introduce the
data model, explain the rules that keep datasets consistent, and describe
common workflows in scientific computing and CFD.

If you are new to the package, start with {doc}`installation` and the
{doc}`quickstart`, then read the chapters in order. For detailed
signatures and return types, consult the {doc}`../api/dataset` reference.
For direct access to files without materializing a Dataset, see
{doc}`migration`.

```{toctree}
:maxdepth: 2

installation
quickstart
data-model
comparison
creating
arrays
vectors
selection
integrals
gradients
sharing
metadata
plotting
io
migration
```
