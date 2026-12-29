"""Helpers shared by the tests."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


def reordered_node_maps(
    node_maps: Sequence[npt.NDArray[np.integer]],
    node_order: npt.NDArray[np.intp],
    cell_order: npt.NDArray[np.intp],
) -> list[npt.NDArray[np.integer]]:
    """Put the node maps of a zone in the node numbering and cell order of a reference.

    Args:
        node_maps: The node map of each section of the zone, 0-based.
        node_order: Result of ``tecio.match_nodes`` for the zone.
        cell_order: Result of ``tecio.match_cells`` for the zone.

    Returns:
        The node maps, which compare exactly with those of the reference zone.
    """
    renumber = np.argsort(node_order)
    reordered = []
    offset = 0
    for node_map in node_maps:
        cells = cell_order[offset : offset + len(node_map)] - offset
        reordered.append(renumber[node_map][cells])
        offset += len(node_map)
    return reordered


def scramble_zone(
    coords: Sequence[npt.NDArray[Any]],
    maps: Sequence[npt.NDArray[np.integer]],
    seed: int,
) -> tuple[
    list[npt.NDArray[Any]],
    list[npt.NDArray[np.integer]],
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
]:
    """Renumber the nodes and shuffle the cells of each section, as SZPLT may.

    Returns:
        The coordinates, the node maps, the node permutation (new node ``i`` is old
        node ``perm[i]``) and the cell permutation (new cell ``i`` is old cell
        ``cell_perm[i]``, counting through the sections).
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(coords[0]))
    inverse = np.argsort(perm)
    cell_perm = []
    scrambled = []
    offset = 0
    for node_map in maps:
        order = rng.permutation(len(node_map))
        scrambled.append(inverse[node_map][order])
        cell_perm.append(order + offset)
        offset += len(node_map)
    return [c[perm] for c in coords], scrambled, perm, np.concatenate(cell_perm)


def open_descriptors(directory: str | os.PathLike) -> list[str] | None:
    """List the paths of this process's open file descriptors inside *directory*.

    Descriptors of files that have since been deleted or replaced are included: they
    are what a leaked handle to a replaced file looks like. Reads ``/proc/self/fd`` on
    Linux and uses ``fcntl(F_GETPATH)`` on macOS.

    Returns:
        The sorted paths, or ``None`` on a platform where descriptors cannot be listed.
    """
    root = os.path.realpath(directory)
    paths: list[str] = []
    if sys.platform.startswith("linux"):
        for name in os.listdir("/proc/self/fd"):
            try:
                target = os.readlink(f"/proc/self/fd/{name}")
            except OSError:
                continue
            paths.append(target.removesuffix(" (deleted)"))
    elif sys.platform == "darwin":
        import fcntl

        f_getpath = getattr(fcntl, "F_GETPATH", 50)
        for name in os.listdir("/dev/fd"):
            try:
                buf = fcntl.fcntl(int(name), f_getpath, bytes(1024))
            except OSError:
                continue
            paths.append(buf.split(b"\0", 1)[0].decode(errors="replace"))
    else:
        return None
    return sorted(p for p in paths if p == root or p.startswith(root + os.sep))


def directory_state(directory: str | os.PathLike) -> dict[str, bytes]:
    """Return the bytes of every file in *directory*, hidden files included."""
    return {
        f.name: f.read_bytes() for f in sorted(Path(directory).iterdir()) if f.is_file()
    }
