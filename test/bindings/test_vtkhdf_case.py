# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Spec for the case index over a run's VTKHDF files (``neon.vtkhdf.case``).

Two regions, as a multi-region case writes them: ``hot``, one unit hexahedron with a
patch ``top`` (its upper face), and ``cold``, one unit cube as a ``VTK_POLYHEDRON``.
Every file is a :class:`~neon.vtkhdf.VtkHdfWriter`'s, its cell field ``T``
naming region and step (``hot``: ``100 + step``, ``top``: ``200 + step``, ``cold``:
``300 + step``), so a block read from the wrong file or step shows. The index is read
by VTK's own ``vtkHDFReader`` from another working directory, as ParaView opens it;
values are compared exactly (stored and read back as float64). The polyhedron's volume,
as pyvista computes it from its faces, is 1 to ``rtol=1e-12`` (round-off on unit
coordinates). A rerun into the same directory starts a region's file anew, so a
record of the previous run no longer describes it; the regions' MPI layout is
``test_vtkhdf_case_mpi.py``'s.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import neon
from neon.vtkhdf import PolyhedronFaces, UnstructuredMesh, VtkHdfWriter
from neon.vtkhdf.case import Block, record_region, write_case_index

pytestmark = pytest.mark.skipif(not neon.__has_hdf5__, reason="NeoN built without HDF5")
h5py = pytest.importorskip("h5py")
vtk_to_numpy = pytest.importorskip("vtkmodules.util.numpy_support").vtk_to_numpy
vtkHDFReader = pytest.importorskip("vtkmodules.vtkIOHDF").vtkHDFReader

CUBE_POINTS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)
HEXAHEDRON = UnstructuredMesh(CUBE_POINTS, np.arange(8), np.array([0, 8]), np.array([12]))
TOP = UnstructuredMesh(CUBE_POINTS[4:], np.arange(4), np.array([0, 4]), np.array([9]))
POLYHEDRON = UnstructuredMesh(
    CUBE_POINTS,
    np.arange(8),
    np.array([0, 8]),
    np.array([42]),
    faces=PolyhedronFaces(
        connectivity=np.array(
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        ).ravel(),
        offsets=np.arange(0, 25, 4),
        cell_faces=np.arange(6),
        cell_offsets=np.array([0, 6]),
    ),
)
HOT = [Block(("hot", "internalMesh"), Path("hot/internalMesh.vtkhdf"))]
HOT_AND_TOP = [*HOT, Block(("hot", "patches", "top"), Path("hot/patches/top.vtkhdf"))]
COLD = [Block(("cold", "internalMesh"), Path("cold/internalMesh.vtkhdf"))]
TIMES = (0.1, 0.2)


def _write(
    directory: Path, blocks: list[Block], meshes: list, first: float, times: Sequence[float]
) -> None:
    """A step at each of ``times`` of ``T = first + 100 * block + step`` into each block's file."""
    writers = [VtkHdfWriter(directory / b.file, mesh) for b, mesh in zip(blocks, meshes)]
    for step, time in enumerate(times):
        for number, writer in enumerate(writers):
            writer.write(time, cell_data={"T": np.array([first + 100 * number + step])})


@pytest.fixture
def case_output(tmp_path: Path) -> Path:
    """Both regions written for both steps and recorded."""
    directory = tmp_path / "VTK"
    _write(directory, HOT_AND_TOP, [HEXAHEDRON, TOP], 100.0, TIMES)
    _write(directory, COLD, [POLYHEDRON], 300.0, TIMES)
    record_region(directory, "hot", HOT_AND_TOP)
    record_region(directory, "cold", COLD)
    return directory


def _read(path: Path, time: float) -> Any:
    """The collection VTK reads from the index at ``time``."""
    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    # no UpdateInformation first: VTK 9.7's reader then reads a collection's first step
    reader.UpdateTimeStep(time)
    return reader


def _block_T(reader: Any) -> list[float]:
    """Each block's ``T``, in block order."""
    collection = reader.GetOutput()
    return [
        float(vtk_to_numpy(collection.GetPartition(i, 0).GetCellData().GetArray("T"))[0])
        for i in range(collection.GetNumberOfPartitionedDataSets())
    ]


def test_case_index_reads_each_block_at_a_later_step(
    case_output: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    write_case_index(case_output, ["hot", "cold"])
    monkeypatch.chdir(tmp_path)  # the links resolve beside the index, not in the cwd

    reader = _read(case_output.resolve() / "case.vtkhdf", TIMES[1])

    assert _block_T(reader) == [101.0, 201.0, 301.0]


def test_case_index_assembly_names_regions_and_patches(case_output: Path) -> None:
    write_case_index(case_output, ["hot", "cold"])

    collection = _read(case_output / "case.vtkhdf", TIMES[0]).GetOutput()

    assembly = collection.GetDataAssembly()
    assert [assembly.GetNodeName(n) for n in assembly.GetChildNodes(0, False)] == ["hot", "cold"]
    top = assembly.GetFirstNodeByPath("/assembly/hot/patches/top")
    assert list(assembly.GetDataSetIndices(top)) == [1]


def test_case_index_keeps_the_polyhedron(case_output: Path) -> None:
    write_case_index(case_output, ["hot", "cold"])

    cold = _read(case_output / "case.vtkhdf", TIMES[0]).GetOutput().GetPartition(2, 0)

    assert cold.GetCellType(0) == 42
    assert cold.GetCell(0).GetNumberOfFaces() == 6


def test_case_index_has_the_steps_every_region_has(tmp_path: Path) -> None:
    directory = tmp_path / "VTK"
    _write(directory, HOT, [HEXAHEDRON], 100.0, TIMES)
    _write(directory, COLD, [POLYHEDRON], 300.0, TIMES[:1])
    record_region(directory, "hot", HOT)
    record_region(directory, "cold", COLD)

    write_case_index(directory, ["hot", "cold"])

    with h5py.File(directory / "case.vtkhdf", "r") as f:
        assert [f[f"VTKHDF/Block{i}/Steps"].attrs["NSteps"] for i in range(2)] == [1, 1]
        assert list(f["VTKHDF/Block0/Steps/Values"]) == [TIMES[0]]


def test_case_index_has_the_times_every_region_has(tmp_path: Path) -> None:
    directory = tmp_path / "VTK"
    _write(directory, HOT, [HEXAHEDRON], 100.0, TIMES)
    _write(directory, COLD, [POLYHEDRON], 300.0, (TIMES[0], 0.3))
    record_region(directory, "hot", HOT)
    record_region(directory, "cold", COLD)

    write_case_index(directory, ["hot", "cold"])

    with h5py.File(directory / "case.vtkhdf", "r") as f:
        assert [f[f"VTKHDF/Block{i}/Steps"].attrs["NSteps"] for i in range(2)] == [1, 1]
        assert list(f["VTKHDF/Block1/Steps/Values"]) == [TIMES[0]]


def test_case_index_of_regions_without_files_has_no_blocks(tmp_path: Path) -> None:
    record_region(tmp_path, "hot", [])

    written = write_case_index(tmp_path, ["hot"])

    with h5py.File(tmp_path / "case.vtkhdf", "r") as f:
        assert written
        assert list(f["VTKHDF"]) == ["Assembly"]


def test_case_index_waits_for_a_region_rerun_since_its_record(case_output: Path) -> None:
    _write(case_output, HOT_AND_TOP, [HEXAHEDRON, TOP], 100.0, TIMES[:1])
    record_region(case_output, "hot", HOT_AND_TOP)
    _write(case_output, COLD, [POLYHEDRON], 300.0, TIMES[:1])  # not yet recorded

    written = write_case_index(case_output, ["hot", "cold"])

    assert not written
    assert not (case_output / "case.vtkhdf").exists()


def test_case_index_imports_without_fcntl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fcntl", None)  # as on Windows
    monkeypatch.delitem(sys.modules, "neon.vtkhdf.case")

    case = importlib.import_module("neon.vtkhdf.case")

    assert case.INDEX_NAME == "case.vtkhdf"


def test_case_index_waits_for_every_region(tmp_path: Path) -> None:
    directory = tmp_path / "VTK"
    _write(directory, HOT, [HEXAHEDRON], 100.0, TIMES[:1])
    record_region(directory, "hot", HOT)

    written = write_case_index(directory, ["hot", "cold"])

    assert not written
    assert not (directory / "case.vtkhdf").exists()


def test_case_index_polyhedron_reads_in_pyvista(case_output: Path) -> None:
    pyvista = pytest.importorskip("pyvista")  # not a test dependency
    write_case_index(case_output, ["hot", "cold"])
    # pyvista 0.49 wraps no PartitionedDataSetCollection: its blocks, one by one
    cold = pyvista.wrap(_read(case_output / "case.vtkhdf", TIMES[0]).GetOutput().GetPartition(2, 0))

    sizes = cold.compute_cell_sizes(length=False, area=False)

    assert list(cold.celltypes) == [42]
    np.testing.assert_allclose(sizes["Volume"], [1.0], rtol=1e-12, err_msg="cold: cube volume")
