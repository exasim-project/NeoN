# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Spec for the VTKHDF writer under ``mpirun``: one part per rank in one file.

``_vtkhdf_mpi_driver.py`` runs on two ranks, rank 0 a hexahedron (8 points),
rank 1 a tetrahedron (4 points, its own numbering), two steps of a point field
``T = 100 * rank + 10 * step + local point index`` and a cell field
``p = step + 0.5 * rank``. Every rank writes its own part collectively, so the
file has two parts whose mesh arrays and per-step data follow each other in rank
order. A third layout puts a rank without cells between them. The ranks run in a
subprocess: the test process has no MPI of its own, and its timeout turns a hang
in a collective into a failure. Array comparisons are exact: the values are stored
and read back as float64 with no arithmetic in between, so any difference is a
layout bug. The writer compresses by default (deflate after shuffle), so every MPI
test writes filtered datasets collectively; one stores the fields as float32, whose
values here (integers and halves) are exact in it, and one continues that file from
0.1 asking for float64: the collective writer reopens the compressed file and the
fields keep the float32 they were written with.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _vtkhdf_mpirun import driver_env, mpirun, needs_mpi

import neon

needs_hdf5 = pytest.mark.skipif(not neon.__has_hdf5__, reason="NeoN built without HDF5")
h5py = pytest.importorskip("h5py")
vtk_to_numpy = pytest.importorskip("vtkmodules.util.numpy_support").vtk_to_numpy
vtkHDFReader = pytest.importorskip("vtkmodules.vtkIOHDF").vtkHDFReader

DRIVER = Path(__file__).parent / "_vtkhdf_mpi_driver.py"
MISMATCH_DRIVER = Path(__file__).parent / "_vtkhdf_mpi_mismatch_driver.py"
T_STEP_1 = [10, 11, 12, 13, 14, 15, 16, 17, 110, 111, 112, 113]

pytestmark = [needs_hdf5, needs_mpi]


def _driver_command(ranks: int, path: Path, *layout: str) -> list[str]:
    """``mpirun`` of the driver on ``ranks`` ranks, writing ``path``; ``layout`` names the parts."""
    return [str(mpirun()), "-np", str(ranks), sys.executable, str(DRIVER), str(path), *layout]


def test_vtkhdf_writer_mpi_writes_one_part_per_rank(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"

    subprocess.run(
        _driver_command(2, path), check=True, capture_output=True, env=driver_env(), timeout=120
    )

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]

        assert list(root["NumberOfPoints"]) == [8, 4]
        assert list(root["NumberOfCells"]) == [1, 1]
        assert list(root["NumberOfConnectivityIds"]) == [8, 4]
        assert list(root["Offsets"]) == [0, 8, 0, 4]
        assert list(root["Connectivity"]) == [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]
        assert list(root["Types"]) == [12, 10]
        assert list(root["Steps/NumberOfParts"]) == [2, 2]


def test_vtkhdf_writer_mpi_step_data_follows_rank_order(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"

    subprocess.run(
        _driver_command(2, path), check=True, capture_output=True, env=driver_env(), timeout=120
    )

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        point = root["Steps/PointDataOffsets/T"][1]
        cell = root["Steps/CellDataOffsets/p"][1]

        np.testing.assert_array_equal(
            root["PointData/T"][point : point + 12],
            T_STEP_1,
            err_msg="hex,tet: point data T at step 1",
        )
        np.testing.assert_array_equal(
            root["CellData/p"][cell : cell + 2],
            [1.0, 1.5],
            err_msg="hex,tet: cell data p at step 1",
        )


def test_vtkhdf_writer_mpi_parts_read_in_vtk_at_a_later_step(tmp_path: Path) -> None:
    path = tmp_path / "hexAndTet.vtkhdf"

    subprocess.run(
        _driver_command(2, path), check=True, capture_output=True, env=driver_env(), timeout=120
    )

    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    reader.UpdateTimeStep(0.2)
    parts = reader.GetOutput()

    assert (parts.GetNumberOfPartitions(), parts.GetNumberOfPoints()) == (2, 12)
    assert parts.GetNumberOfCells() == 2
    T = [vtk_to_numpy(parts.GetPartition(i).GetPointData().GetArray("T")) for i in range(2)]
    np.testing.assert_array_equal(
        np.concatenate(T), T_STEP_1, err_msg="hex,tet in VTK: point data T at step 1"
    )


def test_vtkhdf_writer_mpi_keeps_a_rank_without_cells_as_an_empty_part(tmp_path: Path) -> None:
    path = tmp_path / "hexEmptyTet.vtkhdf"

    subprocess.run(
        _driver_command(3, path, "hex,empty,tet"),
        check=True,
        capture_output=True,
        env=driver_env(),
        timeout=120,
    )

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert list(root["NumberOfPoints"]) == [8, 0, 4]
        assert list(root["NumberOfCells"]) == [1, 0, 1]
        assert list(root["NumberOfConnectivityIds"]) == [8, 0, 4]
        assert list(root["Offsets"]) == [0, 8, 0, 0, 4]
        assert list(root["Steps/NumberOfParts"]) == [3, 3]
        assert list(root["Steps/PointDataOffsets/T"]) == [0, 12]
        expected_T = [10, 11, 12, 13, 14, 15, 16, 17, 210, 211, 212, 213]
        np.testing.assert_array_equal(
            root["PointData/T"][12:24], expected_T, err_msg="hex,empty,tet: point data T at step 1"
        )
        np.testing.assert_array_equal(
            root["CellData/p"][2:4], [1.0, 2.0], err_msg="hex,empty,tet: cell data p at step 1"
        )


def test_vtkhdf_writer_mpi_raises_on_every_rank_for_different_field_names(tmp_path: Path) -> None:
    path = tmp_path / "mismatch.vtkhdf"
    command = [str(mpirun()), "-np", "2", sys.executable, str(MISMATCH_DRIVER), str(path)]

    done = subprocess.run(
        command, check=True, capture_output=True, env=driver_env(), text=True, timeout=60
    )

    assert done.stdout.count("the ranks pass different fields") == 2


def test_vtkhdf_writer_mpi_compresses_float32_fields_with_an_empty_part(tmp_path: Path) -> None:
    path = tmp_path / "hexEmptyTet.vtkhdf"

    subprocess.run(
        _driver_command(3, path, "hex,empty,tet", "f32"),
        check=True,
        capture_output=True,
        env=driver_env(),
        timeout=120,
    )

    with h5py.File(path, "r") as f:
        T = f["VTKHDF/PointData/T"]
        assert (T.dtype, T.compression, T.shuffle) == (np.float32, "gzip", True)
        assert f["VTKHDF/Points"].compression == "gzip"
        expected_T = [10, 11, 12, 13, 14, 15, 16, 17, 210, 211, 212, 213]
        np.testing.assert_array_equal(T[12:24], expected_T, err_msg="hex,empty,tet: f32 T")


def test_vtkhdf_writer_mpi_restart_keeps_the_compressed_float32_fields(tmp_path: Path) -> None:
    path = tmp_path / "hexEmptyTet.vtkhdf"
    first = _driver_command(3, path, "hex,empty,tet", "f32")
    subprocess.run(first, check=True, capture_output=True, env=driver_env(), timeout=120)

    subprocess.run(
        _driver_command(3, path, "hex,empty,tet", "f64", "0.1"),
        check=True,
        capture_output=True,
        env=driver_env(),
        timeout=120,
    )

    with h5py.File(path, "r") as f:
        T = f["VTKHDF/PointData/T"]
        assert (T.dtype, T.compression, len(T)) == (np.float32, "gzip", 24)
        assert list(f["VTKHDF/Steps/Values"]) == [0.1, 0.2]
        expected_T = [10, 11, 12, 13, 14, 15, 16, 17, 210, 211, 212, 213]
        np.testing.assert_array_equal(T[12:24], expected_T, err_msg="hex,empty,tet: restarted T")
