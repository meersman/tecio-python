# Console scripts

```{eval-rst}
.. py:module:: tecio.cli
```

The console scripts provide standalone commands for common Tecplot file
operations. All commands accept `--help` for their arguments and usage.

See {doc}`../user-guide/installation` to install the tools with pip or pipx.

## Inspection and metadata

```{eval-rst}
.. currentmodule:: tecio.cli

.. autosummary::
   :toctree: cli

   tecdump
   tecstats
   tecaux
```

## Format conversion and export

```{eval-rst}
.. currentmodule:: tecio.cli

.. autosummary::
   :toctree: cli

   teconvert
   tec2mat
   tectable
```

## Data selection and modification

```{eval-rst}
.. currentmodule:: tecio.cli

.. autosummary::
   :toctree: cli

   tecextract
   tecslice
   tecstack
   tecmerge
   tecscale
   tecfix
   tecelretyp
```
