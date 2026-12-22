"""Checks of the ParaView reader plugin, run with ParaView's ``pvpython``.

Usage: ``pvpython reader_checks.py <output dir> [check ...]``. Prints one JSON object,
the result of every check by name: ``"ok"`` or the error.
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
from vtkmodules.vtkCommonDataModel import (
    VTK_HEXAHEDRON,
    VTK_PYRAMID,
    VTK_TETRA,
    VTK_WEDGE,
    vtkCompositeDataSet,
)
from vtkmodules.vtkFiltersGeneral import vtkCellValidator
from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
sys.path.insert(0, os.environ.get("TECIO_PYTHONPATH") or str(ROOT))
sys.path.insert(0, str(TESTS))

from create_test_data import create_femixed_volume  # noqa: E402

from tecio import Dataset  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "plugins" / "paraview" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Reader = _load("TecplotTecioReader")

CHECKS = {}


def check(func):
    CHECKS[func.__name__] = func
    return func


def _read(path=None, time=None, **properties):
    """Run the reader on *path* (one or several files) and return its output."""
    reader = Reader.TecplotReader()
    paths = path if isinstance(path, list) else [path]
    for p in paths:
        reader.AddFileName(str(p))
    for name, value in properties.items():
        getattr(reader, f"Set{name}")(value)
    if time is None:
        reader.Update()
    else:
        reader.UpdateTimeStep(time)
    return reader, reader.GetOutputDataObject(0)


def _blocks(output) -> list:
    return [output.GetBlock(i) for i in range(output.GetNumberOfBlocks())]


def _names(output) -> list[str]:
    return [
        output.GetMetaData(i).Get(vtkCompositeDataSet.NAME())
        for i in range(output.GetNumberOfBlocks())
    ]


def _points(block) -> np.ndarray:
    return numpy_support.vtk_to_numpy(block.GetPoints().GetData())


def _address(obj) -> str:
    return obj.__this__


@check
def onera_files(out: Path) -> None:
    """Blocks, coordinates and arrays match what tecio reads."""
    for name in ("Onera.szplt", "Onera.plt"):
        path = TESTS / name
        ds = Dataset(str(path))
        _, output = _read(path)
        assert _names(output) == [z.title for z in ds.zones], _names(output)
        for block, zone in zip(_blocks(output), ds.zones, strict=True):
            assert block.GetNumberOfPoints() == zone.num_nodes
            assert block.GetNumberOfCells() == zone.num_elements
            xyz = np.column_stack([zone.get_array(a).ravel() for a in ("x", "y", "z")])
            np.testing.assert_allclose(_points(block), xyz)
            np.testing.assert_allclose(
                numpy_support.vtk_to_numpy(block.GetPointData().GetArray("Pressure")),
                zone.get_array("Pressure").ravel(),
            )


def _groups_file(path: Path) -> Dataset:
    """A zone with a 2-D vector, the reference velocity, a 2-D and a 3-D tensor."""
    n = 6
    nodes = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]])
    data = {
        "x": np.array([0, 1, 0, 1, 0, 1.0]),
        "y": np.array([0, 0, 1, 1, 2, 2.0]),
        "z": np.zeros(n),
    }
    names = ["u", "v", "w", "tx", "ty", "sxx", "syy", "sxy"]
    names += ["axx", "ayy", "azz", "axy", "ayz", "axz"]
    for k, name in enumerate(names):
        data[name] = np.arange(n) + 10.0 * k
    ds = Dataset()
    ds.create_fe_zone(title="z", zone_type="FETRIANGLE", node_map=nodes, data=data)
    ds.set_grid(x="x", y="y", z="z")
    ds.set_vector("Flow", ["u", "v", "w"])
    ds.set_reference_variable(u="u", v="v", w="w")
    ds.set_vector("Shear", ["tx", "ty"])
    ds.set_tensor("S2", ["sxx", "syy", "sxy"])
    ds.set_tensor("A", ["axx", "ayy", "azz", "axy", "ayz", "axz"])
    ds.write(str(path))
    return ds


def _vtk(array) -> np.ndarray:
    return numpy_support.vtk_to_numpy(array)


@check
def vectors_and_tensors(out: Path) -> None:
    """Vectors and tensors become multi-component arrays named after them."""
    path = out / "groups.szplt"
    ds = _groups_file(path)
    _, output = _read(path)
    block = _blocks(output)[0]
    pd = block.GetPointData()
    names = {pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())}
    assert names == {"x", "y", "z", "Flow", "Shear", "S2", "A"}, names
    assert pd.GetVectors().GetName() == "Flow"
    zone = ds.zones[0]
    shear = pd.GetArray("Shear")
    assert shear.GetNumberOfComponents() == 3
    assert [shear.GetComponentName(i) for i in range(2)] == ["tx", "ty"]
    assert not shear.GetComponentName(2)
    np.testing.assert_array_equal(_vtk(shear)[:, 1], zone.get_array("ty"))
    np.testing.assert_array_equal(_vtk(shear)[:, 2], 0.0)
    s2 = _vtk(pd.GetArray("S2"))
    assert s2.shape == (6, 6)
    np.testing.assert_array_equal(s2[:, 3], zone.get_array("sxy"))
    np.testing.assert_array_equal(s2[:, [2, 4, 5]], 0.0)
    a = pd.GetArray("A")
    assert [a.GetComponentName(i) for i in range(6)] == [
        "axx",
        "ayy",
        "azz",
        "axy",
        "ayz",
        "axz",
    ]
    # The group items are not field data, other variable aux is
    fd = output.GetFieldData()
    fields = {fd.GetAbstractArray(i).GetName() for i in range(fd.GetNumberOfArrays())}
    assert not any("Vector" in f or "Tensor" in f for f in fields), fields
    # Unchecking every component leaves the tensor out
    reader, output = _read(path)
    for name in ("axx", "ayy", "azz", "axy", "ayz", "axz"):
        reader.GetDataArraySelection().DisableArray(name)
    reader.Modified()
    reader.Update()
    pd = reader.GetOutputDataObject(0).GetBlock(0).GetPointData()
    assert pd.GetArray("A") is None and pd.GetArray("axx") is None


@check
def groups_round_trip(out: Path) -> None:
    """Reader output written by the writer has the variables and groups again."""
    path = out / "groups_in.plt"
    ds = _groups_file(path)
    Writer = _load("TecplotTecioWriter")
    _, output = _read(path)
    writer = Writer.TecplotWriter()
    writer.SetInputDataObject(output)
    back = out / "groups_out.szplt"
    writer.SetFileName(str(back))
    writer.Write()
    again = Dataset(str(back))
    assert set(again.variable_names) == set(ds.variable_names), again.variable_names
    assert again.vectors == ds.vectors, again.vectors
    assert again.tensors == ds.tensors, again.tensors
    for name in ds.variable_names:
        np.testing.assert_array_equal(
            again.zones[0].get_array(name), ds.zones[0].get_array(name)
        )


def _transient(path: Path) -> None:
    """Three time steps of two zones, each zone's grid shared by its strand."""
    ds = Dataset()
    nodes = np.array([[0, 1, 2], [1, 3, 2]])
    grids = [(np.arange(4.0), np.arange(4.0) ** 2), (np.arange(4.0) + 5, np.ones(4))]
    first: list = []
    for step, time in enumerate((0.0, 1.0, 2.0)):
        for strand, (x, y) in enumerate(grids, start=1):
            if step == 0:
                zone = ds.create_fe_zone(
                    title=f"z{strand}",
                    zone_type="FETRIANGLE",
                    node_map=nodes,
                    data={"x": x, "y": y, "p": np.full(4, step + strand / 10)},
                    solution_time=time,
                    strand_id=strand,
                )
                first.append(zone)
            else:
                source = first[strand - 1]
                zone = ds.create_fe_zone(
                    title=f"z{strand}",
                    zone_type="FETRIANGLE",
                    num_nodes=4,
                    num_elements=2,
                    data={
                        "x": source.variables["x"],
                        "y": source.variables["y"],
                        "p": np.full(4, step + strand / 10),
                    },
                    solution_time=time,
                    strand_id=strand,
                )
                zone.share_connectivity(source)
    ds.set_grid("x", "y")
    ds.write(path)


@check
def shared_grid_converted_once(out: Path) -> None:
    """A grid that does not move is one set of VTK points and cells for every step."""
    path = out / "transient.plt"
    _transient(path)
    reader = Reader.TecplotReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    assert list(reader.GetTimestepValues()) == [0.0, 1.0, 2.0]
    seen = []
    for time in (0.0, 1.0, 2.0):
        reader.UpdateTimeStep(time)
        output = reader.GetOutputDataObject(0)
        blocks = _blocks(output)
        assert len(blocks) == 2
        np.testing.assert_array_equal(
            numpy_support.vtk_to_numpy(blocks[1].GetPointData().GetArray("p")),
            time + 0.2,
        )
        seen.append([(_address(b.GetPoints()), _address(b.GetCells())) for b in blocks])
    assert seen[0] == seen[1] == seen[2], seen
    assert seen[0][0] != seen[0][1]  # two grids
    # The grid is read again only when it is asked for as an array
    reader.GetDataArraySelection().DisableArray("x")
    reader.GetDataArraySelection().DisableArray("y")
    reader.UpdateTimeStep(1.0)
    block = reader.GetOutputDataObject(0).GetBlock(0)
    assert block.GetPointData().GetArray("x") is None
    np.testing.assert_array_equal(_points(block)[:, 1], np.arange(4.0) ** 2)


@check
def femixed_zone(out: Path) -> None:
    """Every section becomes cells of its VTK type, all with a positive volume."""
    x, y, z, shapes, maps = create_femixed_volume()
    ds = Dataset()
    ds.create_femixed_zone(
        title="mixed",
        cell_shapes=shapes,
        node_maps=maps,
        data={"x": x, "y": y, "z": z, "c": np.arange(4.0)},
        locations={"c": "cell"},
    )
    path = out / "femixed.szplt"
    ds.write(path)
    _, output = _read(path)
    block = output.GetBlock(0)
    types = [block.GetCellType(i) for i in range(block.GetNumberOfCells())]
    assert types == [VTK_TETRA, VTK_PYRAMID, VTK_WEDGE, VTK_HEXAHEDRON], types
    np.testing.assert_array_equal(
        numpy_support.vtk_to_numpy(block.GetCellData().GetArray("c")), np.arange(4.0)
    )
    sizes = vtkCellSizeFilter()
    sizes.SetInputData(block)
    sizes.Update()
    volume = numpy_support.vtk_to_numpy(
        sizes.GetOutput().GetCellData().GetArray("Volume")
    )
    assert (volume > 0).all(), volume
    # VTK's own check of the faces, whichever wedge order this VTK uses
    validator = vtkCellValidator()
    validator.SetInputData(block)
    validator.Update()
    states = numpy_support.vtk_to_numpy(
        validator.GetOutput().GetCellData().GetArray("ValidityState")
    )
    assert not states.any(), states


@check
def grid_and_solution_files(out: Path) -> None:
    """GridFileName gives the grid of a SOLUTION file."""
    ds = Dataset()
    ds.create_fe_zone(
        title="tri",
        zone_type="FETRIANGLE",
        node_map=[[0, 1, 2], [1, 3, 2]],
        data={"x": np.arange(4.0), "y": np.arange(4.0) ** 2, "p": np.arange(4.0) + 1},
    )
    ds.set_grid("x", "y")
    for ext in ("szplt", "plt"):
        solution, grid = out / f"solution.{ext}", out / f"grid.{ext}"
        ds.write(solution, grid=grid)
        _, output = _read(solution, GridFileName=str(grid))
        block = output.GetBlock(0)
        assert block.GetNumberOfCells() == 2, ext
        np.testing.assert_array_equal(_points(block)[:, 1], np.arange(4.0) ** 2)
        np.testing.assert_array_equal(
            numpy_support.vtk_to_numpy(block.GetPointData().GetArray("p")),
            np.arange(4.0) + 1,
        )


@check
def file_series(out: Path) -> None:
    """Files without strands are time steps of their own, numbered from 0."""
    paths = []
    for step in range(3):
        ds = Dataset({"x": np.arange(3.0), "p": np.full(3, float(step))})
        path = out / f"series_{step}.szplt"
        ds.write(path)
        paths.append(path)
    reader = Reader.TecplotReader()
    for path in paths:
        reader.AddFileName(str(path))
    reader.UpdateInformation()
    assert list(reader.GetTimestepValues()) == [0.0, 1.0, 2.0]
    for step in range(3):
        reader.UpdateTimeStep(float(step))
        block = reader.GetOutputDataObject(0).GetBlock(0)
        np.testing.assert_array_equal(
            numpy_support.vtk_to_numpy(block.GetPointData().GetArray("p")), step
        )


@check
def options(out: Path) -> None:
    """Redimensionalize and CellDataToPointData change the arrays read."""
    ds = Dataset()
    ds.create_ordered_zone(
        title="a",
        dimensions=(3, 2),
        data={
            "x": np.tile(np.arange(3.0), (2, 1)).T,
            "y": np.tile(np.arange(2.0), (3, 1)),
            "p": np.full((3, 2), 300.0),
            "c": np.array([[1.0], [3.0]]),
        },
        locations={"c": "cell"},
    )
    ds.set_grid("x", "y")
    ds.set_reference_variable(pressure="p")
    ds.set_reference_constant(pressure=100.0)
    ds.nondimensionalize("p")
    path = out / "options.plt"
    ds.write(path)

    _, output = _read(path)
    p = output.GetBlock(0).GetPointData().GetArray("p")
    np.testing.assert_allclose(numpy_support.vtk_to_numpy(p), 3.0)
    _, output = _read(path, Redimensionalize=1, CellDataToPointData=1)
    block = output.GetBlock(0)
    p = block.GetPointData().GetArray("p")
    np.testing.assert_allclose(numpy_support.vtk_to_numpy(p), 300.0)
    assert block.GetCellData().GetArray("c") is None
    c = numpy_support.vtk_to_numpy(block.GetPointData().GetArray("c"))
    np.testing.assert_allclose(c, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    _read(path, ReportValidation=1)  # prints, must not fail


@check
def paraview_proxy(out: Path) -> None:
    """The plugin loads in ParaView, and its FileName property takes a series."""
    from paraview import servermanager, simple

    simple.LoadPlugin(str(ROOT / "plugins" / "paraview" / "TecplotTecioReader.py"))
    paths = []
    for step in range(2):
        path = out / f"proxy_{step}.szplt"
        Dataset({"x": np.arange(3.0), "p": np.full(3, float(step))}).write(path)
        paths.append(str(path))
    reader = simple.OpenDataFile(paths)
    assert reader is not None
    assert list(reader.FileName) == paths, list(reader.FileName)
    assert list(reader.TimestepValues) == [0.0, 1.0]
    reader.UpdatePipeline(1.0)
    data = servermanager.Fetch(reader)
    block = data.GetBlock(0)
    np.testing.assert_array_equal(
        numpy_support.vtk_to_numpy(block.GetPointData().GetArray("p")), 1.0
    )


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
