# tecio-python

A Python interface for reading, writing, and analyzing Tecplot data files.

This package wraps Tecplot's TecIO C library for reading and writing binary
SZL (`.szplt`) and PLT (`.plt`, `.bin`) formats as well as providing
read/write utilities for ASCII DAT (`.dat`, `.tec`) files. The
{class}`~tecio.Dataset` interface represents these data in memory with
NumPy arrays for scientific analysis; {func}`tecio.open` provides direct
file access.

The Tecplot data format is organised around *zones*, a flexible object that
can represent a structured or unstructured block, subdomain, or boundary
surface of a CFD solution, a single time step in a transient dataset, or a
line or scatter point in a plot. Zone data may be *structured* (IJK-ordered
matrix) or *unstructured* (nodes and cells with an explicit connectivity
map). A file may contain both grid and solution data, or just one or the other
via the GRID and SOLUTION file types.

All zones in a dataset share the same variable list, though individual
variables may be marked *passive* (no data for that zone) or *shared* from
another zone to avoid storing redundant data, commonly used to share grid
coordinates across time steps. Auxiliary data can be attached at the dataset,
variable, or zone level as free-form key-value strings. Special `Common.*`
auxiliary data keys are recognised by Tecplot 360 EX on load and can be used
to automatically configure axis variables, velocity vectors, the default
contour variable, and more.

The SZL (`.szplt`) format additionally uses a proprietary node-map compression
algorithm that produces significantly smaller files compared to the classic
PLT format, particularly for large unstructured meshes.

> The TecIO C library is proprietary software distributed by Tecplot,
  Inc. under a permissive license agreement. This package is an independent
  utility and is not affiliated with or endorsed by Tecplot, Inc. Use of
  `tecio` requires the shared library for the binary formats, available
  from a Tecplot installation or standalone TecIO distribution, but does not require an active Tecplot
  license.

---

## Documentation

- **[Installation](installation.md)** — installation and shared library requirements.
- **[Quickstart](quickstart.md)** — a first dataset and direct file access.
- **[User guide](user-guide/index.md)** — the in-memory data model, variables,
  ordered and finite-element zones, selection, transient data, sharing,
  reference quantities, and file I/O.
- **[API reference](api/index.md)** — signatures, attributes and methods for the
  in-memory and file-oriented interfaces, enums, and TecIO C wrappers.
- **[Command-line tools](api/cli.md)** — common file operations from the shell.
- **[Changelog](changelog.md)** — changes and migration notes by release.

Third-party integrations and worked examples are listed in the navigation.

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting started

installation
quickstart
user-guide/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

api/index
api/cli
changelog
genindex
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Integrations

plugins/paraview
plugins/matlab
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Examples and demonstrations

_demos/lorenz/lorenz
```
