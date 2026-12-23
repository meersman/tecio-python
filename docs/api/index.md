# API reference

```{eval-rst}
.. py:module:: tecio
```

Reference documentation for the in-memory dataset, file-oriented
interface, utility functions, and console scripts. For introductory
examples, see the {doc}`../user-guide/index`.

## In-memory data

The {doc}`dataset` reference describes the editable data container and
the objects that make up a dataset.

| Object | Description |
|---|---|
| {class}`~tecio.Dataset` | Collection of zones and dataset-wide metadata. |
| {class}`~tecio.Zone` | A region or solution time step, including topology and variables. |
| {class}`~tecio.Variable` | Values and metadata associated with a variable in a zone. |
| {class}`~tecio.AuxData` | Auxiliary name–value metadata. |
| {class}`~tecio.Located` | NumPy array with an associated value location. |
| {class}`~tecio.PassiveVariable` | Representation of a passive variable. |
| {class}`~tecio.Sharing` | Information about sharing values or connectivity between zones. |

The {doc}`dataset` reference also covers mesh and connectivity utilities,
warnings, and data-loading helpers.

The {doc}`plotting` reference covers {func}`tecio.plot`, `ds.plot` and
plotting backends.

## File access

| Interface | Description |
|---|---|
| {func}`tecio.open` | Open a Tecplot file for reading, writing, or appending. |
| {doc}`readers` | Access data, metadata, and connectivity in an existing file. |
| {doc}`writers` | Write ordered and finite-element zones to a new file. |
| {class}`~tecio.AppendWrite` | Append new zones to an existing file. |
| {class}`~tecio.AppendReadWrite` | Read an existing file and append new zones. |
| {doc}`writer-examples` | Complete file-oriented writing examples. |

## Constants and low-level access

| Topic | Description |
|---|---|
| {doc}`constants` | File types, zone types, data types, value locations, and other enumerations. |
| {doc}`indexing` | Python and Tecplot indexing conventions. |
| {doc}`libtecio` | Direct wrappers for the TecIO C library. |
| {doc}`legacy_plt_versions` | Reading older PLT file versions. |

## Console scripts

The {doc}`cli` are standalone command-line tools installed with the
package. Each command has its own reference page detailing its arguments
and usage.

| Command | Description |
|---|---|
| {doc}`tecdump <cli/tecio.cli.tecdump>` | Print the contents of a Tecplot file. |
| {doc}`tecstats <cli/tecio.cli.tecstats>` | Compute per-variable descriptive statistics. |
| {doc}`tecaux <cli/tecio.cli.tecaux>` | Add, remove, or export auxiliary metadata. |
| {doc}`teconvert <cli/tecio.cli.teconvert>` | Convert between Tecplot file formats. |
| {doc}`tec2mat <cli/tecio.cli.tec2mat>` | Convert a Tecplot file to MATLAB format. |
| {doc}`tectable <cli/tecio.cli.tectable>` | Convert a delimited table to ordered Tecplot zones. |
| {doc}`tecextract <cli/tecio.cli.tecextract>` | Extract selected variables or zones. |
| {doc}`tecslice <cli/tecio.cli.tecslice>` | Slice ordered zones or select solution times. |
| {doc}`tecmerge <cli/tecio.cli.tecmerge>` | Combine zones from multiple files. |
| {doc}`tecscale <cli/tecio.cli.tecscale>` | Scale or offset variable values. |
| {doc}`tecfix <cli/tecio.cli.tecfix>` | Set invalid variable arrays to passive. |
| {doc}`tecelretyp <cli/tecio.cli.tecelretyp>` | Retype degenerate finite-element zones. |

```{toctree}
:hidden:
:maxdepth: 1

dataset
plotting
open
readers
writers
append_write
append_read_write
writer-examples
constants
indexing
libtecio
legacy_plt_versions
```
