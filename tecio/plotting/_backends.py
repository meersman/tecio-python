"""Plotting backends: the library that draws a spec.

matplotlib is the default. Another library is added as a backend: an object
with the drawing functions of :mod:`tecio.plotting._matplotlib`, registered with
:func:`register_backend` or as an entry point of the group
``tecio.plotting_backends``, as pandas does with ``pandas_plotting_backends``.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

__all__ = ["get_backend", "register_backend", "set_backend"]

ENTRY_POINT_GROUP = "tecio.plotting_backends"

_BUILTIN = {"matplotlib": "tecio.plotting._matplotlib"}
_registered: dict[str, Any] = {}
_current = "matplotlib"


def register_backend(name: str, backend: Any) -> None:
    """Register *backend* under *name*, for ``backend=name`` or :func:`set_backend`.

    Args:
        name: Name of the backend.
        backend: A module or object with the drawing functions, such as
            ``draw_lines(spec, ax=None, legend=None, **kwargs)``.
    """
    _registered[name] = backend


def set_backend(name: str) -> None:
    """Make *name* the backend of plots that do not name one.

    Raises:
        ValueError: If no backend has that name.
    """
    global _current
    get_backend(name)
    _current = name


def get_backend(name: str | None = None) -> Any:
    """Return the backend *name*, the current one by default.

    Raises:
        ValueError: If no backend has that name.
    """
    name = name or _current
    if name in _registered:
        return _registered[name]
    if name in _BUILTIN:
        backend = import_module(_BUILTIN[name])
    else:
        found = [ep for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name == name]
        if not found:
            known = sorted({*_BUILTIN, *_registered})
            raise ValueError(f"No plotting backend {name!r}, the backends are {known}.")
        backend = found[0].load()
    _registered[name] = backend
    return backend
