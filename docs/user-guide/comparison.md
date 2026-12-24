# Comparison with other data models

The tecio {class}`~tecio.Dataset` combines a zone-based field model with
direct access to NumPy arrays. Other data containers offer different
advantages, depending on the structure of the data and the operations
to be performed.

## pandas

A one-dimensional ordered zone with all variables at the same value
location can be represented in a [pandas DataFrame](https://pandas.pydata.org/docs/user_guide/dsintro.html)
without losing the sampled values or their order: each variable becomes
a column. Separate metadata or grid information may need to be retained
for a complete round trip.

A DataFrame is often preferable for parametric databases, experimental
observations, and scattered samples in a high-dimensional space. Its
flexible column types, indexing, joins, grouping, and
[wide range of I/O formats](https://pandas.pydata.org/docs/user_guide/io.html)
are useful when the rows do not belong to a mesh. Conversely, representing
a multidimensional or unstructured zone in tables requires additional
information to preserve connectivity, nodal and cell-centered locations,
and zone relationships.

## xarray

An ordered zone maps naturally to an
[xarray Dataset](https://docs.xarray.dev/en/stable/user-guide/data-structures.html):
logical grid axes become named dimensions, and coordinate arrays can
describe either Cartesian or curvilinear grids. A time dimension is
particularly convenient when the mesh has the same logical shape at
each time.

xarray is preferable when operations depend on named coordinates,
automatic alignment, broadcasting, or chunked arrays. Cell-centered
and nodal fields need distinct dimensions; unstructured connectivity and
multiblock meshes require additional conventions or a collection of
datasets, such as a DataTree. In tecio these are properties of the zones,
and arrays are not automatically aligned or broadcast between zones.

## VTK

[VTK](https://book.vtk.org/en/latest/VTKBook/05Chapter5.html) has structured
and unstructured mesh types, point and cell data, and composite datasets.
These correspond closely to Tecplot zones and value locations.

VTK is preferable for mesh-based visualization and general geometric
operations, such as isosurfaces, clipping, and resampling onto another grid.
tecio has planar slices, lines and point probes, and otherwise provides a
NumPy-oriented interface for editing field components, preserving Tecplot's variable schema and sharing relationships,
and writing native Tecplot files. Converting between the two models
requires a mapping of cell types and metadata.

## CGNS

[CGNS](https://cgns.org/standard/SIDS/time.html) describes structured and
unstructured CFD zones, grid coordinates, flow solutions, and time-dependent
data in a standardized hierarchy. It also provides explicit descriptions of
boundary conditions and interfaces between blocks.

CGNS is particularly useful for exchanging meshes and solver inputs or
outputs with their physical and numerical metadata. tecio focuses on
field data and post-processing in an existing Tecplot representation.
Not all CGNS solver or block-interface information has a corresponding
Tecplot representation.

## HDF5

[HDF5](https://portal.hdfgroup.org/documentation/hdf5/latest/_intro_h_d_f5.html)
provides general-purpose hierarchical storage for arrays and attributes,
including chunking, compression, and partial I/O. It does not prescribe
how coordinates, connectivity, field components, or time are organized.
For example, CGNS defines one such hierarchy using HDF5.

HDF5 is useful when an application needs a custom storage schema or
efficient access to selected portions of large arrays. The tecio Dataset
already defines how mesh topology, value locations, and field arrays are
related, so the data can be written directly to a Tecplot file.

The choice of model therefore depends on the task. For examples of how
different mesh types and times are combined in tecio, see
{doc}`data-model`. Randall Munroe's
[xkcd 927, *Standards*](https://xkcd.com/927/) illustrates the difficulty
of unifying these representations; tecio is an interface to an existing
format rather than another universal standard.
