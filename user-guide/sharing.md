# Sharing data and transient solutions

## Understanding shared arrays

Zones share variable data, and connectivity, by holding the same array
objects. The identity of the shared array is independent of which zone is written
first. On export, the first selected zone holding an array stores it and
subsequent zones reference that zone. Sharing therefore survives removing, reordering or combining zones, and
writing a subset.

```python
second["x"] = first["x"]  # share by assigning the same array
ds.share_variables(["x", "y"], source=0)  # every zone shares the grid of zone 0
ds.share_connectivity(source=0)

ds.merge_grids()  # find zones with the same grid and share it
ds.merge_connectivity()

ds.branch_sharing()  # give every zone its own copy
ds.branch_sharing(variables=["p"], zones=["wing"])  # only some
ds.branch_connectivity()

zone.variables["x"].sharing.source  # the zone that holds the data first
zone.variables["x"].sharing.zones  # every zone that shares it
zone.connectivity_sharing  # the same for the connectivity
```

Changing the owner's array in place changes every zone that holds it. Guarded operations emit a {class}`~tecio.SharingWarning`. Located views of an array in a later sharing zone are read-only; to edit
that zone independently, assign a new array. Use
{meth}`~tecio.Dataset.branch_sharing` to give a zone its own copy first.

{meth}`~tecio.Dataset.merge_grids` compares a zone with the earlier zones of its
type and size, cheapest check first: the range of each grid variable, then the
values in the order they are stored. The same unstructured grid can also be
stored with its nodes and cells in another order. Such a classic finite-element
or FEMIXED zone is matched node by node and cell by cell, with
{func}`~tecio.match_nodes` and {func}`~tecio.match_cells`, and its other
variables are put in the order of the zone it then shares from. Pass
`reorder=False` to share only grids stored in the same order.

Array sharing is explicit identity-based storage, not mesh interpolation.
When different meshes are matched, grid coordinates and connectivity must
represent the same mesh before sharing is appropriate. Matching cells by
node membership can recognize reversed local ordering; replacing connectivity
with that of the reference mesh also establishes its ordering. Mesh
matching is not a general orientation or element-quality check.

A warning guard is not a substitute for ownership. Previously acquired
NumPy views, raw `values` arrays, and views in other datasets may still
reference the same storage. Use a deep copy when independent storage
is essential.

## Time and strands

Tecplot represents transient data as a collection of zones. Each zone has
a solution time and strand ID. A positive strand ID groups the same
physical region across time; a strand ID of zero describes a static
region. Different regions can belong to different strands, and a dataset
can contain both transient and static zones.

For a stationary mesh, coordinate arrays need not be duplicated at
each time. The following example creates two blocks at three times.
Each block shares its coordinates across its own time steps.

```{figure} ../_static/dataset/strands.svg
:alt: Two physical blocks, each on its own strand, with independent field values at three times and shared grid coordinates along the strand.
:width: 100%

Zones are the block/time pairs. Time and strand ID identify the physical
relationship; array identity establishes sharing.
```

```{literalinclude} ../_examples/transient_blocks.py
:language: python
:lines: 3-21
```

The pressure is recomputed each time; reusing the same coordinate arrays
establishes sharing. In a moving-mesh solution, use the actual coordinate
arrays for each time and share only where the meshes genuinely coincide.

To process a single strand or time, select zones explicitly:

```python
strand = [z for z in ds.zones if z.strand_id == 1]
strand.sort(key=lambda z: z.solution_time)
pressure_history = np.stack([z["p"] for z in strand])
```

Here the leading dimension is chosen by the caller. The package does not
automatically stack variables or expose a dedicated time or strand dimension.
Different zones could have different grid shapes or even different
topologies, so an automatic stack would not be well-defined in general.
