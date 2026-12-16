# tecio

```{eval-rst}
.. container:: tecio-home-intro

   .. image:: _static/tecio-mark.svg
      :alt: tecio logo
      :class: dark-light tecio-diagram tecio-home-logo
      :width: 160px

   .. container:: tecio-home-lead

      Scientific data in Tecplot format, accessible from Python.

      Work with structured and unstructured meshes using NumPy arrays,
      read and write native Tecplot files, and automate CFD post-processing
      without an active Tecplot license.
```

```{eval-rst}
.. container:: tecio-home-grid

   .. container:: tecio-home-card

      :doc:`Getting started <quickstart>`

      Install tecio and create, read, or write your first dataset.

   .. container:: tecio-home-card

      :doc:`User guide <user-guide/index>`

      Learn the data model and common scientific workflows.

   .. container:: tecio-home-card

      :doc:`API reference <api/index>`

      Find classes, functions, methods, and console scripts.
```

## Key features

- **Native Tecplot files.** Read and write SZL, PLT, and ASCII DAT files
  with a common interface.
- **Mesh-aware data model.** Represent ordered and finite-element zones,
  surface and volume meshes, and transient or multiblock solutions.
- **NumPy interoperability.** Access field values as arrays, perform
  calculations, and write the results back to a Tecplot file.
- **Post-processing tools.** Convert, inspect, extract, and manipulate
  files from the command line, or use the ParaView and MATLAB integrations.

## Example

A two-dimensional flow solution with compatible velocity components
`u` and `v` in each zone
can be loaded, augmented with a derived quantity, and written to a new file:

```python
import numpy as np
import tecio

ds = tecio.Dataset("flow.szplt")
for zone in ds.zones:
    u, v = zone["u"], zone["v"]
    zone["speed"] = np.hypot(u, v)

ds.write("flow_speed.szplt")
```

The {class}`~tecio.Dataset` interface keeps the mesh topology, fields, and
metadata together. For direct, file-oriented access, use {func}`tecio.open`.
Both interfaces are introduced in the {doc}`quickstart`.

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
changelog
genindex
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Command Line Interface

Console Scripts <api/cli>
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
:maxdepth: 2
:caption: Examples

examples/index
_demos/lorenz/lorenz
```
