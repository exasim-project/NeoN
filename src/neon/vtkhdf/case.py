# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""One VTKHDF file over a case's VTKHDF files: :func:`record_region`, :func:`write_case_index`.

A case of several regions writes a file per region and dataset, each with a
:class:`~neon.vtkhdf.VtkHdfWriter` on the communicator of the region's processes;
the case index joins them for ParaView. It needs h5py.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from neon.vtkhdf import _h5py

#: The case index in the output directory, and where the regions' records are.
INDEX_NAME = "case.vtkhdf"
RECORDS = ".records"


class Block(NamedTuple):
    """One dataset of the case: its place in the index's assembly and its file.

    ``assembly`` is the path of the dataset in the tree ParaView shows, e.g.
    ``("air", "patches", "inlet")``; ``file`` is relative to the output directory.
    """

    assembly: tuple[str, ...]
    file: Path


def _block_record(directory: Path, block: Block) -> dict[str, Any]:
    """What the index needs of a block's file: its attributes, datasets and steps."""
    h5py = _h5py()
    datasets: list[str] = []
    steps: dict[str, Any] = {}

    def add(name: str, item: Any) -> None:
        if not isinstance(item, h5py.Dataset):
            return
        if name.startswith("Steps/"):
            steps[name.removeprefix("Steps/")] = item[()].tolist()
        else:
            datasets.append(name)

    with h5py.File(directory / block.file, "r") as f:
        root = f["VTKHDF"]
        root.visititems(add)
        return {
            "assembly": list(block.assembly),
            "file": block.file.as_posix(),
            "type": root.attrs["Type"].decode(),
            "version": [int(v) for v in root.attrs["Version"]],
            "datasets": sorted(datasets),
            "steps": steps,
            "stamp": _stamp(directory / block.file),
        }


def _stamp(path: Path) -> list[int] | None:
    """The file's size and modification time, which a write changes; ``None``: no file."""
    if not path.exists():
        return None
    status = path.stat()
    return [status.st_size, status.st_mtime_ns]


def record_region(directory: Path, region: str, blocks: Sequence[Block]) -> None:
    """Record what the case index needs of ``region``'s files, after a write of them.

    Call it on the region's root process once its files hold the step; the record
    (``<directory>/.records/<region>.json``) replaces the previous one atomically, so
    :func:`write_case_index` never reads half of it, nor the region's HDF5 files. The
    record holds for the files as they are: once they are written again (the next step,
    or a rerun that starts them anew), the index waits for the next record.
    Example::

        cells = Block(("air", "internalMesh"), Path("air/internalMesh.vtkhdf"))
        record_region(Path("VTK"), "air", [cells])
    """
    records = directory / RECORDS
    records.mkdir(parents=True, exist_ok=True)
    temporary = records / f"{region}.json.tmp"
    temporary.write_text(json.dumps([_block_record(directory, block) for block in blocks]))
    os.replace(temporary, records / f"{region}.json")


@contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Hold the lock of the case index, against the other regions' processes and threads."""
    import fcntl  # POSIX only: imported here, so the module still imports on Windows

    (directory / RECORDS).mkdir(parents=True, exist_ok=True)
    with (directory / RECORDS / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def write_case_index(directory: Path, regions: Sequence[str]) -> bool:
    """Rewrite ``<directory>/case.vtkhdf`` over the regions' records; ``False``: one is not current.

    The index is a VTKHDF ``PartitionedDataSetCollection``: one block per recorded
    file, the blocks in an ``Assembly`` of their :attr:`Block.assembly` paths. A
    block's arrays are external links into its file, so the index stays small; its
    ``Steps`` are copied, truncated to the first times every block has, equal to
    ``1e-12`` relative, so the index reads consistently while a region is a step
    ahead. The regions must write at the same times: from the first time one of them
    lacks, the index has no steps. A record is not current when it is missing or its
    files were written since (a rerun, or a region in the middle of its write); the
    index is then left as it is, and the region's next record rewrites it. Safe to call
    from every region after its :func:`record_region`, on threads or processes: a lock
    orders the rewrites, each to a temporary file renamed over the index. Example::

        write_case_index(Path("VTK"), ["air", "pcb"])
    """
    with _locked(directory):
        paths = [directory / RECORDS / f"{region}.json" for region in regions]
        if not all(path.exists() for path in paths):
            return False
        blocks = [block for path in paths for block in json.loads(path.read_text())]
        if any(_stamp(directory / block["file"]) != block["stamp"] for block in blocks):
            return False
        temporary = directory / f"{INDEX_NAME}.tmp"
        _write_index(temporary, blocks, _common_steps(blocks))
        os.replace(temporary, directory / INDEX_NAME)
    return True


def _common_steps(blocks: list[dict[str, Any]]) -> int:
    """How many first steps all ``blocks`` have at the same times."""
    times = [block["steps"]["Values"] for block in blocks]
    common = min((len(values) for values in times), default=0)
    for step in range(common):
        first = times[0][step]
        if not all(math.isclose(values[step], first, rel_tol=1e-12) for values in times):
            return step
    return common


def _write_index(path: Path, blocks: list[dict[str, Any]], n_steps: int) -> None:
    """The index over ``blocks`` with their first ``n_steps`` steps."""
    h5py = _h5py()
    # the reader iterates the groups in creation order, which HDF5 tracks only on request
    with h5py.File(path, "w", track_order=True) as f:
        root = f.create_group("VTKHDF", track_order=True)
        root.attrs["Version"] = (2, 4)
        kind = "PartitionedDataSetCollection"
        root.attrs.create("Type", np.bytes_(kind), dtype=f"S{len(kind)}")
        assembly = root.create_group("Assembly", track_order=True)
        for index, block in enumerate(blocks):
            name = f"Block{index}"
            _write_block(root.create_group(name, track_order=True), block, index, n_steps)
            # the reader names a node after its group, not after a link to a block
            _assembly_group(assembly, block["assembly"])[name] = h5py.SoftLink(f"/VTKHDF/{name}")


def _write_block(group: Any, block: dict[str, Any], index: int, n_steps: int) -> None:
    """One block: its attributes, links to its file's arrays, its steps up to ``n_steps``."""
    h5py = _h5py()
    group.attrs["Index"] = index
    group.attrs["Version"] = block["version"]
    group.attrs.create("Type", np.bytes_(block["type"]), dtype=f"S{len(block['type'])}")
    for data in ("PointData", "CellData"):
        group.create_group(data)
    for dataset in block["datasets"]:
        parent, _, name = dataset.rpartition("/")
        target = group.require_group(parent) if parent else group
        target[name] = h5py.ExternalLink(block["file"], f"/VTKHDF/{dataset}")
    steps = group.create_group("Steps")
    steps.attrs["NSteps"] = n_steps
    for name, values in block["steps"].items():
        steps.create_dataset(name, data=np.asarray(values)[:n_steps])
    for empty in ("PointDataOffsets", "CellDataOffsets"):
        steps.require_group(empty)


def _assembly_group(assembly: Any, path: Sequence[str]) -> Any:
    """The assembly's group at ``path``, made on first use."""
    group = assembly
    for name in path:
        group = group[name] if name in group else group.create_group(name, track_order=True)
    return group
