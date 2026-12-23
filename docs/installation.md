(installation)=
# Installation

## Install with pip

Install the package from [PyPI](https://pypi.org/project/tecio-python/)
into your Python environment:

```bash
pip install tecio-python
```

This installs both the Python API and the console scripts.

## Install the console scripts with pipx

If you only require the command-line tools,
[pipx](https://pipx.pypa.io/) installs them in an isolated environment
and makes them available on your shell's `PATH`.

```bash
pipx install tecio-python
```

See {doc}`api/cli` for the available commands.

(dependencies)=
## Dependencies

| Dependency | Version | Purpose |
|---|---|---|
| Python | 3.10+ | Python runtime |
| [NumPy](https://numpy.org/) | 2.0+ | Numerical arrays and operations |
| [SciPy](https://scipy.org/) (optional) | 1.13+ | Export to MATLAB `.mat` files |
| [matplotlib](https://matplotlib.org/) (optional) | 3.9+ | Plotting datasets |

NumPy is installed automatically. To install the optional SciPy dependency
for `tec2mat`, use the `mat` extra:

```bash
pip install "tecio-python[mat]"
```

For a pipx installation, use `pipx install "tecio-python[mat]"`, or add
SciPy to an existing installation with `pipx inject tecio-python scipy`.

To plot datasets with {meth}`Dataset.plot <tecio.Dataset.plot>`, install
matplotlib with the `plot` extra:

```bash
pip install "tecio-python[plot]"
```

### SciPy compatibility

[SciPy 1.13.0](https://docs.scipy.org/doc/scipy-1.13.0/release/1.13.0-notes.html)
introduced support for NumPy 2.0. Newer Python and NumPy releases may
require a newer version of SciPy. The following table shows compatible
ranges for representative SciPy patch releases, restricted to the
Python and NumPy versions required by tecio.

| SciPy release | Python versions | NumPy versions |
|---|---|---|
| [1.13.1](https://pypi.org/project/scipy/1.13.1/) | 3.10–3.12 | `>=2.0, <2.3` |
| [1.14.1](https://pypi.org/project/scipy/1.14.1/) | 3.10–3.13 | `>=2.0, <2.3` |
| [1.15.3](https://pypi.org/project/scipy/1.15.3/) | 3.10–3.13 | `>=2.0, <2.5` |
| [1.16.3](https://pypi.org/project/scipy/1.16.3/) | 3.11–3.14 | `>=2.0, <2.6` |
| [1.17.1](https://pypi.org/project/scipy/1.17.1/) | 3.11–3.14 | `>=2.0, <2.7` |
| [1.18.0](https://pypi.org/project/scipy/1.18.0/) | 3.12–3.14 | `>=2.0, <2.8` |

These ranges describe SciPy's published requirements and Python wheel
support, not a tecio test matrix. NumPy itself must also support the
selected Python version (for example, Python 3.13 requires NumPy 2.1
or later). In most cases pip resolves a compatible combination
automatically. See the
[SciPy toolchain roadmap](https://docs.scipy.org/doc/scipy/dev/toolchain.html)
and the release metadata for other versions.

(locating-tecio)=
## TecIO shared library

Binary operations that use TecIO require its native shared library,
which is not bundled with the Python package. Obtain it from a Tecplot
360 installation or the standalone [TecIO distribution](https://tecplot.com/products/tecio-library/).
No active Tecplot license is required. The in-memory data model and
ASCII DAT file handling work without the shared library.

The package can locate the library automatically in a standard
Tecplot installation. To select it explicitly, set the environment
variable `TECIO_LIB` to the **full path of the shared library** before
importing `tecio` or running a console script.

Linux:

```bash
export TECIO_LIB=/path/to/libtecio.so
```

macOS:

```bash
export TECIO_LIB=/path/to/libtecio.dylib
```

The package is tested on Linux and macOS. Use a library built for your
operating system and Python process architecture. To retain the setting between shell sessions, add the
corresponding command to your shell startup file (e.g. `~/.bashrc`
or `~/.zshrc`).

Verify the library was located and loaded:

```python
from tecio import libtecio

print(libtecio.LIBRARY_PATH)
print(libtecio.LIBRARY_LOAD_ERROR)
```

On success, `LIBRARY_PATH` is the loaded library's path and
`LIBRARY_LOAD_ERROR` is `None`. A TecIO library from Tecplot 360
EX 2024 R1 or later is recommended for FEMIXED support. Missing
library symbols affect only the corresponding operations; see
{doc}`api/libtecio` for details.

## Install from source

To install a local checkout, run the following from the repository root:

```bash
pip install .
```
