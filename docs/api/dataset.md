# Dataset

The in-memory API for building, editing, selecting, and writing Tecplot
datasets. For narrative explanations and examples, see the
{doc}`../user-guide/index`. For the file-oriented API, see {doc}`readers`
and {doc}`writers`. Complete runnable examples are collected in
{doc}`../examples/index`.

## Data containers and array types

```{eval-rst}
.. currentmodule:: tecio

.. autosummary::
   :toctree: dataset

   Dataset
   Zone
   Variable
   AuxData
   Located
   PassiveVariable
   Sharing
```

## Warnings and helper functions

```{eval-rst}
.. currentmodule:: tecio

.. autosummary::
   :toctree: dataset

   SharingWarning
   ReferenceWarning
   EmptyZoneWarning
   ignore_divide_by_zero
   load_tecplot
   find_alias_file
   read_alias_file
```

```{eval-rst}
.. autodata:: tecio.ALIAS_FILE_NAME
```

## Mesh and connectivity utilities

These functions operate on NumPy coordinate arrays or connectivity maps
without requiring a Dataset. See {doc}`../user-guide/sharing` for their
role in automatic grid matching.

```{eval-rst}
.. currentmodule:: tecio

.. autosummary::
   :toctree: dataset

   match_nodes
   match_cells
   cell_face_neighbors
   classify_cells
   shape_counts
   split_cells_by_shape
   collapse_cells
   collapsed_zone_type
   expand_cells
   degenerate_edges
```

```{eval-rst}
.. currentmodule:: tecio

.. autodata:: UNKNOWN_SHAPE
```
