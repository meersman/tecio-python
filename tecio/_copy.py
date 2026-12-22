"""Copy one zone of an open file reader to an open file writer.

The console scripts and :class:`~tecio.AppendWrite` stream a file zone by zone, so that
only one zone is held in memory at a time. They all write a zone the same way: the
active variables as data, the passive variables and the variables shared from another
zone sparsely, and the connectivity of a finite-element zone, or a share of it. That is
done here once, for every kind of zone, with the changes each tool makes passed in.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy.typing as npt

from ._reader import (
    TecplotFEMixedZoneReader,
    TecplotFEZoneReader,
    TecplotOrderedZoneReader,
    TecplotPolyZoneReader,
    TecplotZoneReader,
)
from ._szl_write import TecplotSzlWriter
from ._writer import TecplotWriter, poly_face_kwargs

__all__ = ["copy_zone"]


def _remap(source: int | None, zone_map: Mapping[int, int] | None) -> int | None:
    """Return the output zone of source zone *source*, ``None`` if it is not written."""
    if source is None:
        return None
    if zone_map is None:
        return source
    return zone_map.get(source)


def copy_zone(
    zone: TecplotZoneReader,
    writer: TecplotWriter,
    *,
    variables: Sequence[int | None] | None = None,
    values: Mapping[int, npt.NDArray[Any]] | None = None,
    passive: Collection[int] = (),
    zone_map: Mapping[int, int] | None = None,
    var_sharing: Mapping[int, int] | None = None,
    con_sharing: int | None = None,
    title: str | None = None,
    solution_time: float | None = None,
    strand_id: int | None = None,
    aux: Mapping[str, str] | None = None,
    dimensions: tuple[int, int, int] | None = None,
    face_neighbors: bool = True,
) -> bool:
    """Write *zone* of an open reader as the next zone of *writer*.

    By default the zone is copied as it is: its variables, sharing, connectivity, face
    neighbors, title, time, strand and auxiliary data. A variable is written as data
    unless it is passive, has no values, or is shared from a zone that is written. A
    variable shared from a zone that is not written gets the values of that zone.

    Args:
        zone: The zone to copy.
        writer: The open writer, whose variables are those of the output file.
        variables: For each output variable, the 0-based index of the source variable
            that it is, or ``None`` for one the zone does not have, which is passive.
            Defaults to every variable of the zone in order.
        values: Arrays to write instead of the values of the zone, by source variable
            index. A variable given here is written as data even if it is shared.
        passive: Source variable indices to write as passive.
        zone_map: Output index of each source zone that is written, for the sharing of
            variables and connectivity and the boundary connections of poly zones.
            ``None`` keeps the source numbering, for a copy of every zone.
        var_sharing: Output zone to share a variable from, by source variable index,
            instead of what the zone holds.
        con_sharing: Output zone to share the connectivity of a finite-element or poly
            zone from, instead of what the zone holds.
        title: Zone title, defaults to that of the zone.
        solution_time: Solution time, defaults to that of the zone.
        strand_id: Strand ID, defaults to that of the zone.
        aux: Zone auxiliary data, defaults to that of the zone. ``{}`` writes none.
        dimensions: Nodes along I, J and K of an ordered zone, needed when *values*
            change its size. Defaults to those of the zone.
        face_neighbors: Write the face-neighbor connections of a classic
            finite-element zone. They are never written to SZPLT, which cannot hold
            them.

    Returns:
        Whether the writer wrote a zone. It skips a zone with no data of its own.

    Raises:
        NotImplementedError: If the zone is not an ordered, classic FE, FEMIXED or
            poly zone.
    """
    readers = zone.variables
    indices: Sequence[int | None] = (
        range(len(readers)) if variables is None else variables
    )
    forced = set(passive)
    replaced = values or {}
    shares = var_sharing or {}

    data: list[npt.NDArray[Any]] = []
    value_locations: list[Any] = []
    passive_vars: set[int] = set()
    sharing: dict[int, int] = {}
    for position, index in enumerate(indices):
        if index is None or index in forced:
            passive_vars.add(position)
            continue
        var = readers[index]
        if index in replaced:
            data.append(replaced[index])
            value_locations.append(var.value_location)
            continue
        if index in shares:
            sharing[position] = shares[index]
            continue
        if var.is_passive():
            passive_vars.add(position)
            continue
        source = _remap(var.shared_zone, zone_map)
        if source is not None:
            sharing[position] = source
            continue
        arr = var.values
        if arr is None or arr.size == 0:
            passive_vars.add(position)
            continue
        data.append(arr)
        value_locations.append(var.value_location)

    zone_aux = dict(zone.auxdata.items()) if aux is None else dict(aux)
    common: dict[str, Any] = {
        "title": zone.title if title is None else title,
        "value_locations": value_locations,
        "passive_vars": passive_vars,
        "var_sharing": sharing,
        "solution_time": zone.solution_time if solution_time is None else solution_time,
        "strand_id": zone.strand_id if strand_id is None else strand_id,
        "aux": zone_aux or None,
    }

    def connectivity() -> int | None:
        if con_sharing is not None:
            return con_sharing
        return _remap(getattr(zone, "shared_connectivity", None), zone_map)

    before = writer.current_zone
    if isinstance(zone, TecplotOrderedZoneReader):
        writer.write_ordered_zone(
            data=data,
            dimensions=zone.dimensions if dimensions is None else dimensions,
            **common,
        )
    elif isinstance(zone, TecplotPolyZoneReader):
        shared = connectivity()
        writer.write_poly_zone(
            zone_type=zone.zone_type,
            data=data,
            con_sharing=shared,
            **({} if shared is not None else poly_face_kwargs(zone, zone_map)),
            **common,
        )
    elif isinstance(zone, TecplotFEZoneReader):
        shared = connectivity()
        if (
            face_neighbors
            and zone.face_neighbor_mode is not None
            and not isinstance(writer, TecplotSzlWriter)
        ):
            common["face_neighbors"] = zone.get_face_connections()
            common["face_neighbor_mode"] = zone.face_neighbor_mode
        writer.write_fe_zone(
            zone_type=zone.zone_type,
            data=data,
            node_map=None if shared is not None else zone.node_map,
            con_sharing=shared,
            **common,
        )
    elif isinstance(zone, TecplotFEMixedZoneReader):
        shared = connectivity()
        writer.write_femixed_zone(
            data=data,
            cell_shapes=None if shared is not None else zone.section_shapes,
            node_maps=None if shared is not None else zone.node_maps,
            con_sharing=shared,
            **common,
        )
    else:
        raise NotImplementedError(
            f"Zone {zone.title!r} is not an ordered, classic FE, FEMIXED or poly zone, "
            "it cannot be copied."
        )
    return writer.current_zone != before
