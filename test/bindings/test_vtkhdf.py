# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Spec for the transient VTKHDF writer (``neon.vtkhdf``), serial.

The mesh mixes cell types: a unit-cube hexahedron (points 0-7) and a tetrahedron
on its top face (points 4, 5, 6 and the apex 8), so the offsets are not a constant
stride. Three steps write a point field ``T = 10 * step + point index`` and a cell
vector ``U = (step, cell, 0)``: every value names its step, so a wrong offset shows.
The file is read back with h5py (the layout) and with VTK's own ``vtkHDFReader``
(that ParaView reads it). Array comparisons are exact: the values are stored and read
back as float64 with no arithmetic in between, so any difference is a layout bug.

The polyhedral mesh is two unit cubes side by side: a hexahedron and the same shape as a
``VTK_POLYHEDRON`` of six faces, as OpenFOAM's ``vtuCells`` hands over a cell no
primitive shape matches. VTK computes each cell's volume from its faces, so a volume of
1 proves the faces close the cell; ``rtol=1e-12`` is round-off on unit coordinates.

A restart reopens the file and drops the steps after the restart time; the steps up to
it keep their values, and the next one appends after them.

Compression (deflate after shuffle, on by default at level 1) is lossless, so the values
read back exactly. ``precision`` stores the fields as float32 or float64; what VTK reads
back is the value rounded to that type (``np.float32(x)``), exactly. The mesh stays float64.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from neon.vtkhdf import PolyhedronFaces, UnstructuredMesh, VtkHdfWriter

import neon

pytestmark = pytest.mark.skipif(not neon.__has_hdf5__, reason="NeoN built without HDF5")
h5py = pytest.importorskip("h5py")
vtk_to_numpy = pytest.importorskip("vtkmodules.util.numpy_support").vtk_to_numpy
vtkCellSizeFilter = pytest.importorskip("vtkmodules.vtkFiltersVerdict").vtkCellSizeFilter
vtkHDFReader = pytest.importorskip("vtkmodules.vtkIOHDF").vtkHDFReader

VTK_TETRA = 10
VTK_HEXAHEDRON = 12
HEX_AND_TET = UnstructuredMesh(
    points=np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
            [0.5, 0.5, 2],
        ]
    ),
    connectivity=np.array([0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 8]),
    offsets=np.array([0, 8, 12]),
    cell_types=np.array([VTK_HEXAHEDRON, VTK_TETRA]),
)
TIMES = (0.1, 0.2, 0.3)
VTK_POLYHEDRON = 42
# the second cube's faces: -x, +x, -y, +y, -z, +z, each outward by the right-hand rule
CUBE_FACES = [
    [1, 5, 6, 2],
    [8, 9, 11, 10],
    [1, 8, 10, 5],
    [2, 6, 11, 9],
    [1, 2, 9, 8],
    [5, 10, 11, 6],
]
HEX_AND_POLYHEDRON = UnstructuredMesh(
    points=np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
            [2, 0, 0],
            [2, 1, 0],
            [2, 0, 1],
            [2, 1, 1],
        ]
    ),
    connectivity=np.array([0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 5, 6, 8, 9, 10, 11]),
    offsets=np.array([0, 8, 16]),
    cell_types=np.array([VTK_HEXAHEDRON, VTK_POLYHEDRON]),
    faces=PolyhedronFaces(
        connectivity=np.array(CUBE_FACES).ravel(),
        offsets=np.arange(0, 25, 4),
        cell_faces=np.arange(6),
        cell_offsets=np.array([0, 0, 6]),
    ),
)


def _point_T(step: int) -> np.ndarray:
    """The point field ``T`` of ``step``: ``10 * step + point index``."""
    return 10.0 * step + np.arange(9.0)


def _cell_U(step: int) -> np.ndarray:
    """The cell vector ``U`` of ``step``: ``(step, cell, 0)``."""
    return np.array([[step, 0, 0], [step, 1, 0]], dtype=float)


def test_vtkhdf_writer_writes_the_mixed_mesh_as_one_part(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET)
    for step, time in enumerate(TIMES):
        out.write(time, point_data={"T": _point_T(step)}, cell_data={"U": _cell_U(step)})

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]

        assert root.attrs["Type"] == b"UnstructuredGrid"
        assert tuple(root.attrs["Version"]) == (2, 1)
        assert list(root["NumberOfPoints"]) == [9]
        assert list(root["NumberOfCells"]) == [2]
        assert list(root["NumberOfConnectivityIds"]) == [12]
        assert list(root["Offsets"]) == [0, 8, 12]
        assert list(root["Types"]) == [12, 10]
        assert list(root["Connectivity"]) == [0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 8]


def test_vtkhdf_writer_steps_share_the_mesh(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET)
    for step, time in enumerate(TIMES):
        out.write(time, point_data={"T": _point_T(step)}, cell_data={"U": _cell_U(step)})

    with h5py.File(path, "r") as f:
        steps = f["VTKHDF/Steps"]

        assert steps.attrs["NSteps"] == 3
        np.testing.assert_array_equal(steps["Values"], TIMES, err_msg="hex+tet: step times")
        assert list(steps["NumberOfParts"]) == [1, 1, 1]
        for name in ("PartOffsets", "PointOffsets", "CellOffsets", "ConnectivityIdOffsets"):
            assert not np.any(steps[name][()]), name


@pytest.mark.parametrize("step", [0, 1, 2])
def test_vtkhdf_writer_data_offsets_find_each_steps_values(tmp_path: Path, step: int) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET)
    for step, time in enumerate(TIMES):
        out.write(time, point_data={"T": _point_T(step)}, cell_data={"U": _cell_U(step)})

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        point = root["Steps/PointDataOffsets/T"][step]
        cell = root["Steps/CellDataOffsets/U"][step]

        np.testing.assert_array_equal(
            root["PointData/T"][point : point + 9],
            _point_T(step),
            err_msg=f"hex+tet: point data T at step {step}",
        )
        np.testing.assert_array_equal(
            root["CellData/U"][cell : cell + 2],
            _cell_U(step),
            err_msg=f"hex+tet: cell data U at step {step}",
        )


def test_vtkhdf_writer_rejects_a_field_of_the_wrong_length(tmp_path: Path) -> None:
    out = VtkHdfWriter(tmp_path / "hexAndTet.vtkhdf", HEX_AND_TET)

    with pytest.raises(ValueError, match="point data T"):
        out.write(0.1, point_data={"T": np.zeros(8)})


def test_vtkhdf_writer_serial_error_keeps_its_type(tmp_path: Path) -> None:
    out = VtkHdfWriter(tmp_path / "hexAndTet.vtkhdf", HEX_AND_TET)

    with pytest.raises(TypeError, match="is not a string"):
        out.write(0.1, point_data={1: np.zeros(9)})


def test_vtkhdf_writer_appends_while_h5py_reads_in_the_same_process(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET)

    for step, time in enumerate(TIMES):
        out.write(time, point_data={"T": _point_T(step)})
        with h5py.File(path, "r") as f:
            assert f["VTKHDF/Steps"].attrs["NSteps"] == step + 1


def test_vtkhdf_writer_names_the_cmake_option_if_the_module_is_not_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(neon._neon, "_VtkHdfWriter")

    with pytest.raises(RuntimeError, match="NeoN_WITH_HDF5=ON"):
        VtkHdfWriter(tmp_path / "hexAndTet.vtkhdf", HEX_AND_TET)


def test_vtkhdf_writer_file_reads_in_vtk_at_a_later_step(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET)
    for step, time in enumerate(TIMES):
        out.write(time, point_data={"T": _point_T(step)}, cell_data={"U": _cell_U(step)})

    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    reader.UpdateTimeStep(TIMES[2])
    grid = reader.GetOutput()

    assert (grid.GetNumberOfPoints(), grid.GetNumberOfCells()) == (9, 2)
    assert [grid.GetCellType(cell) for cell in range(2)] == [12, 10]
    np.testing.assert_array_equal(
        vtk_to_numpy(grid.GetPointData().GetArray("T")),
        _point_T(2),
        err_msg="hex+tet in VTK: point data T at step 2",
    )
    np.testing.assert_array_equal(
        vtk_to_numpy(grid.GetCellData().GetArray("U")),
        _cell_U(2),
        err_msg="hex+tet in VTK: cell data U at step 2",
    )


def _write_cubes(path: Path, times: tuple[float, ...] = TIMES) -> VtkHdfWriter:
    """The hex and the polyhedron with ``T = (10 * step, 10 * step + 1)`` over ``times``."""
    out = VtkHdfWriter(path, HEX_AND_POLYHEDRON)
    for step, time in enumerate(times):
        out.write(time, cell_data={"T": np.array([10.0 * step, 10.0 * step + 1])})
    return out


def _read_vtk(path: Path, time: float) -> Any:
    """The grid VTK's reader reads from ``path`` at ``time``."""
    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    reader.UpdateTimeStep(time)
    return reader.GetOutput()


def test_vtkhdf_writer_polyhedron_reads_in_vtk_with_its_faces(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)

    grid = _read_vtk(path, TIMES[2])

    assert [grid.GetCellType(cell) for cell in range(2)] == [12, 42]
    assert grid.GetCell(1).GetNumberOfFaces() == 6
    np.testing.assert_array_equal(
        vtk_to_numpy(grid.GetCellData().GetArray("T")), [20.0, 21.0], err_msg="cubes: T at step 2"
    )


def test_vtkhdf_writer_polyhedron_closes_its_volume_in_vtk(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)
    sizes = vtkCellSizeFilter()
    sizes.SetInputData(_read_vtk(path, TIMES[0]))

    sizes.Update()

    np.testing.assert_allclose(
        vtk_to_numpy(sizes.GetOutput().GetCellData().GetArray("Volume")),
        [1.0, 1.0],
        rtol=1e-12,
        err_msg="cubes: the cell volumes VTK computes",
    )


def test_vtkhdf_writer_without_polyhedra_stays_version_2_1(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"

    VtkHdfWriter(path, HEX_AND_TET)

    with h5py.File(path, "r") as f:
        assert tuple(f["VTKHDF"].attrs["Version"]) == (2, 1)
        assert "FaceConnectivity" not in f["VTKHDF"]


def test_vtkhdf_writer_restart_keeps_the_steps_up_to_the_restart_time(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)

    out = VtkHdfWriter(path, HEX_AND_POLYHEDRON, restart_time=0.2)

    assert out.times == [0.1, 0.2]


def test_vtkhdf_writer_restart_appends_after_the_kept_steps(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)
    out = VtkHdfWriter(path, HEX_AND_POLYHEDRON, restart_time=0.2)

    out.write(0.25, cell_data={"T": np.array([70.0, 71.0])})

    with h5py.File(path, "r") as f:
        steps = f["VTKHDF/Steps"]
        assert steps.attrs["NSteps"] == 3
        np.testing.assert_array_equal(steps["Values"], [0.1, 0.2, 0.25], err_msg="cubes: times")
        np.testing.assert_array_equal(
            f["VTKHDF/CellData/T"], [0, 1, 10, 11, 70, 71], err_msg="cubes: T of the kept steps"
        )
    np.testing.assert_array_equal(
        vtk_to_numpy(_read_vtk(path, 0.25).GetCellData().GetArray("T")),
        [70.0, 71.0],
        err_msg="cubes in VTK: T of the step after the restart",
    )


@pytest.mark.parametrize("time", [0.2, 0.15])
def test_vtkhdf_writer_refuses_a_time_not_after_the_last_step(tmp_path: Path, time: float) -> None:
    """A restarted run whose clock starts again would otherwise append steps out of order."""
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)
    out = VtkHdfWriter(path, HEX_AND_POLYHEDRON, restart_time=0.2)

    with pytest.raises(ValueError, match="not after the last step 0.2"):
        out.write(time, cell_data={"T": np.array([70.0, 71.0])})

    assert out.times == [0.1, 0.2]


def test_vtkhdf_writer_restart_without_a_file_starts_one(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"

    out = VtkHdfWriter(path, HEX_AND_POLYHEDRON, restart_time=0.2)

    assert out.times == []
    assert path.exists()


def test_vtkhdf_writer_restart_refuses_the_file_of_another_mesh(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)

    with pytest.raises(ValueError, match="another mesh"):
        VtkHdfWriter(path, HEX_AND_TET, restart_time=0.2)


@pytest.mark.parametrize("compression", [0, 1, 9])
def test_vtkhdf_writer_compression_is_lossless_in_vtk(tmp_path: Path, compression: int) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET, compression=compression)
    for step, time in enumerate(TIMES):
        out.write(time, point_data={"T": _point_T(step)}, cell_data={"U": _cell_U(step)})

    grid = _read_vtk(path, TIMES[2])

    np.testing.assert_array_equal(
        vtk_to_numpy(grid.GetPointData().GetArray("T")), _point_T(2), err_msg="compressed T"
    )
    assert grid.GetNumberOfCells() == 2


@pytest.mark.parametrize(
    ("compression", "filters"), [(0, (None, False)), (1, ("gzip", True)), (9, ("gzip", True))]
)
def test_vtkhdf_writer_compresses_mesh_and_fields(
    tmp_path: Path, compression: int, filters: tuple
) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    VtkHdfWriter(path, HEX_AND_TET, compression=compression).write(
        0.1, point_data={"T": _point_T(0)}
    )

    with h5py.File(path, "r") as f:
        for name in ("Points", "Connectivity", "PointData/T"):
            dataset = f["VTKHDF"][name]
            assert (dataset.compression, dataset.shuffle) == filters, name


def test_vtkhdf_writer_is_compressed_by_default(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"

    VtkHdfWriter(path, HEX_AND_TET)

    with h5py.File(path, "r") as f:
        assert f["VTKHDF/Points"].compression_opts == 1


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [("f32", np.float32), ("f64", np.float64)],
)
def test_vtkhdf_writer_stores_fields_at_their_precision(
    tmp_path: Path, precision: str, dtype: type
) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"
    out = VtkHdfWriter(path, HEX_AND_TET, precision=precision)
    T = 300.1 + np.arange(9.0)

    out.write(0.1, point_data={"T": T}, cell_data={"U": _cell_U(1) + 0.3})

    with h5py.File(path, "r") as f:
        assert f["VTKHDF/PointData/T"].dtype == dtype
        assert f["VTKHDF/CellData/U"].dtype == dtype
        assert f["VTKHDF/Points"].dtype == np.float64
    np.testing.assert_array_equal(
        vtk_to_numpy(_read_vtk(path, 0.1).GetPointData().GetArray("T")),
        T.astype(dtype),
        err_msg=f"T stored as {precision}, read by VTK",
    )


@pytest.mark.parametrize("precision", ["f8", "f16"])
def test_vtkhdf_writer_rejects_a_precision_but_f32_and_f64(tmp_path: Path, precision: str) -> None:
    with pytest.raises(ValueError, match=r"precision must be one of \['f32', 'f64'\]"):
        VtkHdfWriter(tmp_path / "a.vtkhdf", HEX_AND_TET, precision=precision)  # type: ignore[arg-type]


def test_vtkhdf_writer_rejects_a_compression_level_above_9(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="compression"):
        VtkHdfWriter(tmp_path / "a.vtkhdf", HEX_AND_TET, compression=10)


def test_vtkhdf_writer_restart_keeps_the_file_s_precision(tmp_path: Path) -> None:
    path = tmp_path / "cubes.vtkhdf"
    _write_cubes(path)
    out = VtkHdfWriter(path, HEX_AND_POLYHEDRON, restart_time=0.2, precision="f32", compression=0)

    out.write(0.25, cell_data={"T": np.array([70.1, 71.1])})

    with h5py.File(path, "r") as f:
        T = f["VTKHDF/CellData/T"]
        assert (T.dtype, T.compression) == (np.float64, "gzip")
        np.testing.assert_array_equal(T[4:], [70.1, 71.1], err_msg="cubes: T after the restart")
