# Comparison with other data models

The Dataset is an in-memory representation of the Tecplot data model. It
is intended to make common CFD workflows feel natural to users of
Tecplot and NumPy, without defining another disk format or requiring a
single global grid.

Other scientific data models serve different purposes.

| Model | Organizing principle | Relationship to tecio |
|---|---|---|
| [VTK](https://book.vtk.org/en/latest/VTKBook/05Chapter5.html) | Points, cells, geometry and associated attributes; composite datasets and visualization algorithms | Both distinguish node and cell values. VTK has a richer topology and visualization pipeline; tecio uses Tecplot zones and ordinary coordinate variables. |
| [CGNS](https://cgns.org/standard/FMM/FlowSolution.html) | Hierarchical CFD representation: bases, zones, grid coordinates, flow solutions and standardized physical metadata | Both organize CFD data into zones. CGNS defines a broader interoperability schema for solver and mesh information; tecio emphasizes editing zone arrays and writing Tecplot files. |
| [HDF5](https://portal.hdfgroup.org/documentation/hdf5/latest/_intro_h_d_f5.html) | Hierarchical groups, multidimensional datasets, attributes and storage options | HDF5 provides storage primitives, not a prescribed CFD mesh schema. Tecplot files retain a particular mesh and field model. |
| [xarray](https://docs.xarray.dev/en/stable/user-guide/data-structures.html) | Named, aligned dimensions, coordinates and labeled arrays | Both expose NumPy-like data and metadata. tecio permits different mesh shapes, topologies and field locations in each zone; it does not automatically align or broadcast data between zones. |
| [pandas](https://pandas.pydata.org/docs/user_guide/dsintro.html) | Labeled rows and columns | A DataFrame is convenient for samples, histories and tables. A Tecplot zone additionally describes grid dimensions or cell connectivity and value locations. |

## Why zones?

A single CFD analysis can contain a volume mesh, boundary surfaces,
profiles, multiple time steps, and several grid resolutions. These do not
naturally fit into one rectangular array with common dimensions. A zone-based
container allows them to coexist while using a dataset-wide list of variable
names and passive entries for missing fields.

```{figure} ../_static/dataset/zone-collection.svg
:alt: Four zones in a single dataset, including a volume, a wall, a line and a later volume solution.
:class: dark-light tecio-diagram
:width: 100%

Different topologies, resolutions, and times can coexist in one dataset.
```

The aim is not to replace VTK's filters, CGNS's standardized CFD schema,
HDF5's storage features, or xarray's labeled-array operations. Instead,
tecio exposes a common set of mesh-aware operations on the data that Tecplot
can represent, while leaving numerical work to NumPy or other analysis tools.

The difficulty of unifying competing formats is captured nicely by Randall
Munroe's [xkcd 927, *Standards*](https://xkcd.com/927/). In this case the
goal is an interface to an existing format rather than a new universal
standard.
