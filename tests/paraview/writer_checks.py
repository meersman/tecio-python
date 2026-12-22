"""Checks of the ParaView writer plugin, run with ParaView's ``pvpython``.

Usage: ``pvpython writer_checks.py <output dir>``. Prints one JSON object, the result
of every check by name: ``"ok"`` or the error.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from vtkmodules.util import numpy_support
from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import (
    VTK_HEXAHEDRON,
    VTK_POLYGON,
    VTK_PYRAMID,
    VTK_QUAD,
    VTK_TETRA,
    VTK_TRIANGLE,
    VTK_WEDGE,
    vtkMultiBlockDataSet,
    vtkStructuredGrid,
    vtkUnstructuredGrid,
)
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("TECIO_PYTHONPATH") or str(ROOT))

import tecio  # noqa: E402
from tecio import FeCellShape, ZoneType  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "plugins" / "paraview" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Writer = _load("TecplotTecioWriter")

CHECKS = {}


def check(func):
    CHECKS[func.__name__] = func
    return func


def _write(data, path: Path, **properties) -> None:
    writer = Writer.TecplotWriter()
    for name, value in properties.items():
        getattr(writer, f"Set{name}")(value)
    writer.SetInputDataObject(data)
    writer.SetFileName(str(path))
    writer.Write()
    assert path.exists(), f"{path.name} was not written"


def _mixed_volume() -> vtkUnstructuredGrid:
    """A hexahedron with a wedge, a pyramid and a tetrahedron, in that order.

    Each cell has the cell value of its VTK type, and every node its index.
    """
    points = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],  # hex bottom
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],  # hex top
            [2, 0, 0],
            [2, 1, 0],  # wedge base on x=1 side, extruded in +x
            [0.5, 0.5, 2],  # pyramid apex over the hex top
            [0.5, -1, 0.5],  # tetra
            [2, 0, 1],  # wedge
        ],
        dtype=np.float64,
    )
    # A Tecplot prism: a triangle whose normal points to the other, on x=1 then x=2.
    # VTK before 9.7 numbers a wedge with the triangles the other way around
    prism = [1, 2, 5, 8, 9, 12]
    order = Writer._wedge_order()
    wedge = [prism[i] for i in order] if order else prism
    cells = [
        (VTK_HEXAHEDRON, [0, 1, 2, 3, 4, 5, 6, 7]),
        (VTK_WEDGE, wedge),
        (VTK_PYRAMID, [4, 5, 6, 7, 10]),
        (VTK_TETRA, [0, 1, 4, 11]),
    ]
    grid = vtkUnstructuredGrid()
    pts = vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(points, deep=True))
    grid.SetPoints(pts)
    for vtk_type, ids in cells:
        grid.InsertNextCell(vtk_type, len(ids), ids)
    kind = numpy_support.numpy_to_vtk(
        np.array([t for t, _ in cells], dtype=np.float64), deep=True
    )
    kind.SetName("kind")
    grid.GetCellData().AddArray(kind)
    node = numpy_support.numpy_to_vtk(
        np.arange(len(points), dtype=np.float64), deep=True
    )
    node.SetName("node")
    grid.GetPointData().AddArray(node)
    return grid


def _volumes(path: Path) -> dict[str, np.ndarray]:
    """Volume of every cell of every zone of *path*, by the signed tetra split."""
    ds = tecio.Dataset(str(path))
    out = {}
    for zone in ds.zones:
        xyz = np.column_stack([zone.get_array(a).ravel() for a in ("x", "y", "z")])
        maps = (
            zip(zone.section_shapes, zone.node_maps, strict=True)
            if zone.zone_type is ZoneType.FEMIXED
            else [(None, zone.node_map)]
        )
        vols = []
        for _, nodes in maps:
            p = xyz[nodes]
            c = p.mean(axis=1)
            vols.append(
                np.abs(
                    np.einsum(
                        "ij,ij->i",
                        p[:, 1] - p[:, 0],
                        np.cross(p[:, 2] - p[:, 0], c - p[:, 0]),
                    )
                )
            )
        out[zone.title] = vols
    return out


@check
def femixed_szplt(out: Path) -> None:
    path = out / "mixed.szplt"
    _write(_mixed_volume(), path)
    ds = tecio.Dataset(str(path))
    assert ds.num_zones == 1
    zone = ds.zones[0]
    assert zone.zone_type is ZoneType.FEMIXED, zone.zone_type
    assert list(zone.section_shapes) == [
        FeCellShape.TETRAHEDRON,
        FeCellShape.PYRAMID,
        FeCellShape.PRISM,
        FeCellShape.HEXAHEDRON,
    ], zone.section_shapes
    # Cell data follows the cells into section order
    np.testing.assert_array_equal(
        zone.get_array("kind"), [VTK_TETRA, VTK_PYRAMID, VTK_WEDGE, VTK_HEXAHEDRON]
    )
    _check_positive(zone)


def _check_positive(zone) -> None:
    """Every cell of *zone* has a positive volume in Tecplot's node order."""
    xyz = np.column_stack([zone.get_array(a).ravel() for a in ("x", "y", "z")])
    sections = (
        list(zip(zone.section_shapes, zone.node_maps, strict=True))
        if zone.zone_type is ZoneType.FEMIXED
        else []
    )
    for shape, nodes in sections:
        for cell in nodes:
            vol = _signed_volume(shape, xyz[cell])
            assert vol > 0, f"{shape.name} cell {cell} has volume {vol}"


# Faces of each shape in Tecplot node order, counterclockwise seen from outside
_FACES = {
    FeCellShape.TETRAHEDRON: [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)],
    FeCellShape.PYRAMID: [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    FeCellShape.PRISM: [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    FeCellShape.HEXAHEDRON: [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ],
}


def _signed_volume(shape, p: np.ndarray) -> float:
    c = p.mean(axis=0)
    vol = 0.0
    for face in _FACES[shape]:
        f = p[list(face)]
        fc = f.mean(axis=0)
        for i in range(len(face)):
            a, b = f[i], f[(i + 1) % len(face)]
            vol += np.dot(np.cross(a - fc, b - fc), fc - c) / 6.0
    return vol


@check
def degenerate_plt(out: Path) -> None:
    path = out / "mixed.plt"
    _write(_mixed_volume(), path)
    ds = tecio.Dataset(str(path))
    assert ds.num_zones == 1
    zone = ds.zones[0]
    assert zone.zone_type is ZoneType.FEBRICK, zone.zone_type
    # Cells keep the order of the block, and the shapes are recovered
    np.testing.assert_array_equal(
        zone.get_array("kind"), [VTK_HEXAHEDRON, VTK_WEDGE, VTK_PYRAMID, VTK_TETRA]
    )
    shapes = tecio.classify_cells(zone.node_map, ZoneType.FEBRICK)
    assert [FeCellShape(s) for s in shapes] == [
        FeCellShape.HEXAHEDRON,
        FeCellShape.PRISM,
        FeCellShape.PYRAMID,
        FeCellShape.TETRAHEDRON,
    ], shapes
    # The node values match the coordinates they were written with
    np.testing.assert_array_equal(
        _mixed_volume_points()[zone.get_array("node").astype(int)],
        np.column_stack([zone.get_array(a) for a in ("x", "y", "z")]),
    )


def _mixed_volume_points() -> np.ndarray:
    grid = _mixed_volume()
    return numpy_support.vtk_to_numpy(grid.GetPoints().GetData())


@check
def mixed_surface_and_merge(out: Path) -> None:
    """Triangles and quads; two blocks with the same grid share it."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], float)
    blocks = vtkMultiBlockDataSet()
    for b in range(2):
        grid = vtkUnstructuredGrid()
        p = vtkPoints()
        p.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
        grid.SetPoints(p)
        grid.InsertNextCell(VTK_QUAD, 4, [0, 1, 2, 3])
        grid.InsertNextCell(VTK_TRIANGLE, 3, [1, 4, 2])
        value = numpy_support.numpy_to_vtk(np.arange(5, dtype=float) + b, deep=True)
        value.SetName("value")
        grid.GetPointData().AddArray(value)
        blocks.SetBlock(b, grid)
    for ext, zone_type in (
        (".szplt", ZoneType.FEMIXED),
        (".plt", ZoneType.FEQUADRILATERAL),
    ):
        path = out / f"surface{ext}"
        _write(blocks, path)
        with tecio.open(str(path)) as r:
            assert [z.zone_type for z in r.zones] == [zone_type] * 2
            second = r.zones[1]
            assert second.variables["x"].shared_zone == 0, ext
            assert second.variables["value"].shared_zone is None
            assert second.shared_connectivity == 0, ext
    path = out / "surface_unmerged.plt"
    _write(blocks, path, MergeGrids=0)
    with tecio.open(str(path)) as r:
        assert r.zones[1].variables["x"].shared_zone is None


@check
def grid_file_and_vector(out: Path) -> None:
    """GridFileName splits the output; Velocity becomes the reference vector."""
    grid = vtkStructuredGrid()
    grid.SetDimensions(3, 2, 1)
    x, y = np.meshgrid(np.arange(3.0), np.arange(2.0), indexing="xy")
    pts = np.column_stack([x.ravel(), y.ravel(), np.zeros(6)])
    p = vtkPoints()
    p.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
    grid.SetPoints(p)
    vel = numpy_support.numpy_to_vtk(np.tile([1.0, 2.0, 3.0], (6, 1)), deep=True)
    vel.SetName("Velocity")
    grid.GetPointData().AddArray(vel)
    path, grid_path = out / "solution.plt", out / "grid.plt"
    _write(grid, path, GridFileName=str(grid_path), Precision=1)
    assert grid_path.exists()
    with tecio.open(str(path)) as r:
        assert r.file_type is tecio.FileType.SOLUTION, r.file_type
    ds = tecio.Dataset([str(grid_path), str(path)])
    assert ds.grid == ("x", "y", "z"), ds.grid
    ref = ds.reference.variable
    assert (ref["u"], ref["v"], ref["w"]) == ("Velocity_X", "Velocity_Y", "Velocity_Z")
    assert ds.reference.property["vector_vars_are_velocity"] is True
    np.testing.assert_array_equal(ds.zones[0].get_array("Velocity_Y"), 2.0)
    assert ds.vectors == {"Velocity": ("Velocity_X", "Velocity_Y", "Velocity_Z")}


def _array(name: str, values: np.ndarray, components: list | None = None):
    arr = numpy_support.numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    arr.SetName(name)
    for i, component in enumerate(components or []):
        if component:
            arr.SetComponentName(i, component)
    return arr


@check
def vectors_and_tensors(out: Path) -> None:
    """Multi-component arrays become vectors and tensors of the file."""
    grid = vtkStructuredGrid()
    grid.SetDimensions(2, 2, 1)
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
    p = vtkPoints()
    p.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
    grid.SetPoints(p)
    stress = np.arange(24.0).reshape(4, 6)
    data = grid.GetPointData()
    data.AddArray(_array("Stress", stress))
    data.AddArray(_array("Grad", np.arange(36.0).reshape(4, 9)))
    # Component names are kept; an unnamed one beside named ones is padding
    data.AddArray(_array("Wind", np.tile([1.0, 2.0, 0.0], (4, 1)), ["wu", "wv", None]))
    data.AddArray(_array("Four", np.ones((4, 4))))
    path = out / "groups.szplt"
    _write(grid, path)
    ds = tecio.Dataset(str(path))
    assert ds.tensors == {
        "Stress": tuple(f"Stress_{c}" for c in ("XX", "YY", "ZZ", "XY", "YZ", "XZ")),
        "Grad": tuple(f"Grad_{a}{b}" for a in "XYZ" for b in "XYZ"),
    }, ds.tensors
    assert ds.vectors == {"Wind": ("wu", "wv")}, ds.vectors
    assert "Four_3" in ds.variable_names
    zone = ds.zones[0]
    np.testing.assert_array_equal(
        zone.tensor("Stress")["YZ"].ravel(order="F"), stress[:, 4]
    )
    np.testing.assert_array_equal(
        zone.tensor("Grad")["ZX"].ravel(order="F"), np.arange(4) * 9 + 6.0
    )


@check
def polygons_beside_triangles(out: Path) -> None:
    """Polygons and triangles of one block become two zones, each with its points."""
    pts = np.array(
        [[0, 0, 0], [1, 0, 0], [1.5, 0.5, 0], [1, 1, 0], [0, 1, 0], [2, 1, 0]], float
    )
    grid = vtkUnstructuredGrid()
    p = vtkPoints()
    p.SetData(numpy_support.numpy_to_vtk(pts, deep=True))
    grid.SetPoints(p)
    grid.InsertNextCell(VTK_POLYGON, 5, [0, 1, 2, 3, 4])
    grid.InsertNextCell(VTK_TRIANGLE, 3, [2, 5, 3])
    blocks = vtkMultiBlockDataSet()
    blocks.SetBlock(0, grid)
    blocks.GetMetaData(0).Set(vtkMultiBlockDataSet.NAME(), "surface")
    path = out / "polygons.plt"
    _write(blocks, path)
    with tecio.open(str(path)) as r:
        assert [z.title for z in r.zones] == [
            "surface (FEPOLYGON)",
            "surface (FETRIANGLE)",
        ], [z.title for z in r.zones]
        poly, tri = r.zones
        assert poly.zone_type is ZoneType.FEPOLYGON
        assert (poly.num_nodes, poly.num_elements, poly.num_faces) == (5, 1, 5)
        assert (tri.num_nodes, tri.num_elements) == (3, 1)


class _TimeSource(VTKPythonAlgorithmBase):
    """A static grid with a field that changes with time."""

    STEPS = (0.0, 0.5, 1.5)

    def __init__(self):
        super().__init__(
            nInputPorts=0, nOutputPorts=1, outputType="vtkMultiBlockDataSet"
        )

    def RequestInformation(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        info.Set(
            vtkStreamingDemandDrivenPipeline.TIME_STEPS(), self.STEPS, len(self.STEPS)
        )
        info.Set(
            vtkStreamingDemandDrivenPipeline.TIME_RANGE(),
            [self.STEPS[0], self.STEPS[-1]],
            2,
        )
        return 1

    def RequestData(self, request, inInfo, outInfo):
        info = outInfo.GetInformationObject(0)
        t = info.Get(vtkStreamingDemandDrivenPipeline.UPDATE_TIME_STEP())
        out = vtkMultiBlockDataSet.GetData(outInfo)
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
        for b in range(2):
            grid = vtkUnstructuredGrid()
            p = vtkPoints()
            p.SetData(numpy_support.numpy_to_vtk(pts + [0, 0, b], deep=True))
            grid.SetPoints(p)
            grid.InsertNextCell(VTK_TRIANGLE, 3, [0, 1, 2])
            grid.InsertNextCell(VTK_TRIANGLE, 3, [1, 3, 2])
            value = numpy_support.numpy_to_vtk(np.full(4, t + b), deep=True)
            value.SetName("value")
            grid.GetPointData().AddArray(value)
            out.SetBlock(b, grid)
        return 1


@check
def all_time_steps(out: Path) -> None:
    path = out / "transient.plt"
    # The Python side of a VTKPythonAlgorithmBase must outlive the pipeline
    source = _TimeSource()
    writer = Writer.TecplotWriter()
    writer.SetWriteAllTimeSteps(1)
    writer.SetInputConnection(source.GetOutputPort())
    writer.SetFileName(str(path))
    writer.Write()
    with tecio.open(str(path)) as r:
        zones = list(r.zones)
        assert len(zones) == 6, len(zones)
        assert [z.solution_time for z in zones] == [0.0, 0.0, 0.5, 0.5, 1.5, 1.5]
        assert [z.strand_id for z in zones] == [1, 2] * 3
        for z in zones[2:]:
            first = 0 if z.strand_id == 1 else 1
            assert z.variables["x"].shared_zone == first, (
                z.title,
                z.variables["x"].shared_zone,
            )
            assert z.shared_connectivity == first
        np.testing.assert_array_equal(zones[5].get_array("value"), 2.5)
    # Without the option, only the current time is written
    path = out / "current.plt"
    writer = Writer.TecplotWriter()
    writer.SetInputConnection(source.GetOutputPort())
    writer.SetFileName(str(path))
    writer.Write()
    with tecio.open(str(path)) as r:
        assert r.num_zones == 2


@check
def paraview_proxy(out: Path) -> None:
    """The plugin loads in ParaView, and Save Data writes with its properties."""
    from paraview import simple

    simple.LoadPlugin(str(ROOT / "plugins" / "paraview" / "TecplotTecioWriter.py"))
    sphere = simple.Sphere()
    path = out / "sphere.szplt"
    simple.SaveData(str(path), proxy=sphere, Precision=2, MergeGrids=0)
    with tecio.open(str(path)) as r:
        assert [z.zone_type for z in r.zones] == [ZoneType.FETRIANGLE]
        assert r.zones[0].variables["x"].data_type is tecio.DataType.DOUBLE
        assert "Normals_X" in r.variable_names


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:] or list(CHECKS)
    results = {}
    for name in names:
        try:
            CHECKS[name](out)
            results[name] = "ok"
        except Exception:  # noqa: BLE001
            results[name] = traceback.format_exc()
    print("RESULTS " + json.dumps(results))


if __name__ == "__main__":
    main()
