# Migrating to the Dataset interface

The v0.5.0 release introduces an in-memory data model alongside the existing
file-oriented API. Existing reader/writer workflows do not need to be
rewritten to use {class}`~tecio.Dataset`.

## Released API changes

The top-level property containing variable names has been renamed:
`reader.variable_names` and `writer.variable_names` replace
`reader.variables` and `writer.variables`. Zone-level `zone.variables`
still returns variable objects. The new `Dataset.variable_names`
property follows the same convention.

```python
with tecio.open("flow.szplt") as reader:
    names = reader.variable_names
    pressure = reader.zones[0].get_array("p")
```

## File-oriented versus in-memory workflows

| Task | File-oriented API | Dataset API |
|---|---|---|
| Read arrays | `r.zones[0].get_array("p")` | `ds.zones[0]["p"]` |
| Variable names | `r.variable_names` | `ds.variable_names` |
| Write an ordered zone | `w.write_ordered_zone(...)` | `ds.create_ordered_zone(...)`, then `ds.write(path)` |
| Missing data | Reader returns `None` | `zone["p"]` returns `PassiveVariable`; `zone.get_array("p")` returns `None` |
| Ordered array rank | Reader uses its file-interface shapes | Dataset uses active nodal axes |

For example, a format conversion that previously needed the reader
metadata and writer keyword arguments can often be expressed as

```python
ds = tecio.Dataset("flow.plt")
ds.write("flow.szplt")
```

Check the format's topology and precision restrictions before conversion.
The file-oriented interface is still preferable when processing one zone
at a time is important for memory use.

## For users of development versions of Dataset

The following changes apply to pre-release snapshots of the new interface,
rather than to versions of the package that did not include Dataset.

| Previous development API | Current API |
|---|---|
| `ds.create_zone(...)` | `create_ordered_zone`, `create_fe_zone`, `create_femixed_zone`, or `create_poly_zone` |
| `zone["p", "cell"] = values` | `zone.add_variable("p", values, location="cell")` |
| `value_location=` in variable creation | `location=` |
| `value_locations=` in zone creation | `locations=` |
| `ds.reference_variables`, `ds.reference_constants` | `ds.reference.variable`, `ds.reference.constant` |
| Assign `None` to remove data | `zone.set_passive("p")` |
| Padded ordered arrays | Natural rank based on active nodal axes; padded input still supported |
| Positional `branch_sharing` arguments | Prefer explicit `variables=...`, `zones=...` |

See the {doc}`../changelog` for the complete change history.
