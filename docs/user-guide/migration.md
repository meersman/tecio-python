# Choosing an interface

{class}`~tecio.Dataset` and {func}`tecio.open` organize data differently.
Choose the interface according to the operation, not the file format.

| | Dataset | Direct file access |
|---|---|---|
| Working data | Editable zone arrays in memory | Reader or writer for an open file |
| Access a field | `ds.zones[0]["p"]` | `reader.zones[0].get_array("p")` |
| Variable names | `ds.variable_names` | `reader.variable_names` |
| Missing field | `PassiveVariable` via bracket access | `None` via `get_array` |
| Ordered array shapes | Natural rank | File-interface shapes (padded to IJK) |
| Write | Build or edit, then `ds.write(...)` | Write zones sequentially |

For repeated calculations, combining data, or editing an existing solution,
use a Dataset. For one-pass processing, inspecting file metadata, or
writing arrays generated sequentially, direct access can reduce memory
use. SZL readers can defer loading individual variable arrays; see
{doc}`../api/readers` for format-dependent details.

Both interfaces use zero-based Python indices except where the low-level
C wrappers retain native TecIO conventions (see {ref}`qs-index-convention`).
