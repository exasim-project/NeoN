# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Spec for the files and the case index of two regions on their own ranks under ``mpirun``.

``_vtkhdf_case_mpi_driver.py`` runs a coupled case on three ranks: rank 0 alone runs
region ``solid``, ranks 1 and 2 region ``fluid``, each region writing its file over the
communicator split off for it, one part per rank, a unit-cube hexahedron with the cell
field ``T = 100 * world rank + step``. ``solid`` writes two steps, ``fluid`` three, so a
collective over all three ranks would hang; the ranks run in a subprocess whose timeout
turns such a hang into a failure. After every step each region's root records its file
and rewrites the case index, the two roots at the same time, so the lock and the records
are what keeps the index whole. Values are compared exactly: stored and read back as
float64 with no arithmetic in between.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from _vtkhdf_mpirun import driver_env, mpirun, needs_mpi

import neon

needs_hdf5 = pytest.mark.skipif(not neon.__has_hdf5__, reason="NeoN built without HDF5")
h5py = pytest.importorskip("h5py")
vtk_to_numpy = pytest.importorskip("vtkmodules.util.numpy_support").vtk_to_numpy
vtkHDFReader = pytest.importorskip("vtkmodules.vtkIOHDF").vtkHDFReader

DRIVER = Path(__file__).parent / "_vtkhdf_case_mpi_driver.py"

pytestmark = [needs_hdf5, needs_mpi]


@pytest.fixture(scope="module")
def case_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The output directory of one ``mpirun -np 3`` of the driver."""
    directory = tmp_path_factory.mktemp("vtkhdf_case_mpi")
    command = [str(mpirun()), "-np", "3", sys.executable, str(DRIVER), str(directory)]
    subprocess.run(command, check=True, capture_output=True, env=driver_env(), timeout=120)
    return directory


def test_case_mpi_region_of_one_rank_writes_its_steps(case_output: Path) -> None:
    with h5py.File(case_output / "solid.vtkhdf", "r") as f:
        root = f["VTKHDF"]

        assert list(root["NumberOfCells"]) == [1]
        assert list(root["Steps/NumberOfParts"]) == [1, 1]
        assert list(root["Steps/Values"]) == [0.1, 0.2]
        assert list(root["CellData/T"]) == [0.0, 1.0]


def test_case_mpi_region_of_two_ranks_writes_a_part_per_rank(case_output: Path) -> None:
    with h5py.File(case_output / "fluid.vtkhdf", "r") as f:
        root = f["VTKHDF"]

        assert list(root["NumberOfCells"]) == [1, 1]
        assert list(root["NumberOfPoints"]) == [8, 8]
        assert list(root["Steps/NumberOfParts"]) == [2, 2, 2]
        assert list(root["Steps/Values"]) == [0.1, 0.2, 0.3]
        # step by step, the parts in rank order
        assert list(root["CellData/T"]) == [100.0, 200.0, 101.0, 201.0, 102.0, 202.0]


def test_case_mpi_index_has_the_steps_both_regions_have(case_output: Path) -> None:
    with h5py.File(case_output / "case.vtkhdf", "r") as f:
        assert [f[f"VTKHDF/Block{i}/Steps"].attrs["NSteps"] for i in range(2)] == [2, 2]
        assert list(f["VTKHDF/Block1/Steps/Values"]) == [0.1, 0.2]


def _part_T(collection: Any, block: int) -> list[float]:
    """The ``T`` of each part of the block, in part order."""
    return [
        float(vtk_to_numpy(collection.GetPartition(block, part).GetCellData().GetArray("T"))[0])
        for part in range(collection.GetNumberOfPartitions(block))
    ]


def test_case_mpi_index_reads_every_part_at_the_last_common_step(case_output: Path) -> None:
    reader = vtkHDFReader()
    reader.SetFileName(str(case_output / "case.vtkhdf"))
    # no UpdateInformation first: VTK 9.7's reader then reads a collection's first step
    reader.UpdateTimeStep(0.2)

    collection = reader.GetOutput()

    assert [_part_T(collection, block) for block in range(2)] == [[1.0], [101.0, 201.0]]
