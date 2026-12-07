# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""Transient VTKHDF output of one static mesh: :class:`VtkHdfWriter`, :class:`VtkHdfFilesWriter`.

The writing is NeoN's C++ ``NeoN::io::VtkHdfWriter`` (``NeoN/io/vtkHdfWriter.hpp``); this
module validates the input on every rank first, so a bad field raises on all of them
instead of leaving some in a collective. It needs NeoN built with ``NeoN_WITH_HDF5=ON``
(``neon.__has_hdf5__``); a communicator is an mpi4py one, and :class:`VtkHdfFilesWriter`'s
index needs h5py.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional, Protocol, TypeVar, Union

import numpy as np

#: How :class:`VtkHdfWriter` stores the fields: IEEE single or double precision.
Precision = Literal["f32", "f64"]
_PRECISION_BITS = {"f32": 32, "f64": 64}


class _FieldLayout(NamedTuple):
    """What one rank passes for one field of a step."""

    kind: str
    name: str
    rows: int
    expected_rows: int
    components: tuple[int, ...]


class PolyhedronFaces(NamedTuple):
    """The faces of a mesh's ``VTK_POLYHEDRON`` (42) cells, as VTKHDF stores them.

    Face ``f`` is the point indices ``connectivity[offsets[f]:offsets[f + 1]]``; cell
    ``c`` has the faces ``cell_faces[cell_offsets[c]:cell_offsets[c + 1]]``, none for
    a cell of a primitive type, so ``cell_offsets`` has one entry per cell plus one.
    A polyhedron's own entry in the mesh's connectivity lists its distinct points.
    Example, one cube as a polyhedron (faces outward)::

        PolyhedronFaces(
            connectivity=np.array(faces).ravel(), offsets=np.arange(0, 25, 4),
            cell_faces=np.arange(6), cell_offsets=np.array([0, 6]),
        )
    """

    connectivity: np.ndarray
    offsets: np.ndarray
    cell_faces: np.ndarray
    cell_offsets: np.ndarray


class MeshExport(Protocol):
    """A mesh as VTK's unstructured-grid arrays; a backend implements it for its mesh.

    Cell ``c`` is the point indices ``connectivity[offsets[c]:offsets[c + 1]]``, of
    the VTK cell type ``cell_types[c]`` (e.g. 10 tetra, 12 hexahedron, 42 polyhedron,
    whose faces :meth:`polyhedron_faces` holds); cells of different types mix. Under
    MPI, the arrays of a rank are its piece, the point indices local to it.
    :class:`UnstructuredMesh` is one from plain arrays; implement this protocol
    instead to adapt a backend's mesh. Example::

        class BackendMesh:
            def __init__(self, mesh: Any) -> None:
                self._mesh = mesh

            def points(self) -> np.ndarray:
                return self._mesh.vertices

            ...  # connectivity, offsets, cell_types and polyhedron_faces alike

        VtkHdfWriter(path, BackendMesh(mesh)).write(0.1, cell_data={"p": p})
    """

    def points(self) -> np.ndarray:
        """``(n_points, 3)`` float."""
        ...

    def connectivity(self) -> np.ndarray:
        """Flat int64, the point indices of all cells."""
        ...

    def offsets(self) -> np.ndarray:
        """``(n_cells + 1,)`` int64 into :meth:`connectivity`, starting at 0."""
        ...

    def cell_types(self) -> np.ndarray:
        """``(n_cells,)`` uint8, the VTK cell type ids."""
        ...

    def polyhedron_faces(self) -> Optional[PolyhedronFaces]:
        """The polyhedra's faces; ``None`` for a mesh of primitive cells only."""
        ...


class UnstructuredMesh:
    """A :class:`MeshExport` from arrays; it holds them, not copies.

    Use it when the mesh already is VTK's arrays; to hand over a backend's mesh
    object without copying it first, implement :class:`MeshExport` on it. Example::

        hex_and_tet = UnstructuredMesh(
            points, connectivity=np.r_[0:8, 4, 5, 6, 8], offsets=np.array([0, 8, 12]),
            cell_types=np.array([12, 10]),
        )
    """

    def __init__(
        self,
        points: np.ndarray,
        connectivity: np.ndarray,
        offsets: np.ndarray,
        cell_types: np.ndarray,
        faces: Optional[PolyhedronFaces] = None,
    ) -> None:
        self._points = points
        self._connectivity = connectivity
        self._offsets = offsets
        self._cell_types = cell_types
        self._faces = faces

    def points(self) -> np.ndarray:
        return self._points

    def connectivity(self) -> np.ndarray:
        return self._connectivity

    def offsets(self) -> np.ndarray:
        return self._offsets

    def cell_types(self) -> np.ndarray:
        return self._cell_types

    def polyhedron_faces(self) -> Optional[PolyhedronFaces]:
        return self._faces


def _ids(values: Any) -> np.ndarray:
    """``values`` as the file's contiguous int64."""
    return np.asarray(values, dtype=np.int64, order="C")


def _face_arrays(faces: Optional[PolyhedronFaces], n_cells: int) -> tuple[np.ndarray, ...]:
    """The four polyhedron arrays; for ``None`` those of a piece without polyhedra."""
    if faces is None:
        return (_ids([]), _ids([0]), _ids([]), np.zeros(n_cells + 1, dtype=np.int64))
    arrays = tuple(_ids(values) for values in faces)
    if len(arrays[3]) != n_cells + 1:
        raise ValueError(f"cell_offsets: {len(arrays[3])} entries, {n_cells + 1} expected")
    return arrays


def _mesh_arrays(mesh: MeshExport) -> dict[str, Any]:
    """The arrays of ``mesh`` in the file's dtypes; ``ValueError`` for inconsistent offsets."""
    arrays: dict[str, Any] = {
        "points": np.asarray(mesh.points(), dtype=float, order="C").reshape(-1, 3),
        "connectivity": _ids(mesh.connectivity()),
        "offsets": _ids(mesh.offsets()),
        "cell_types": np.asarray(mesh.cell_types(), dtype=np.uint8, order="C"),
    }
    n_cells = len(arrays["cell_types"])
    if len(arrays["offsets"]) != n_cells + 1:
        raise ValueError(f"offsets: {len(arrays['offsets'])} entries, {n_cells + 1} expected")
    faces = mesh.polyhedron_faces()
    arrays["faces"] = None if faces is None else _face_arrays(faces, n_cells)
    return arrays


def _prepared_mesh(path: Path, mesh: MeshExport, comm: Any) -> dict[str, Any]:
    """The mesh arrays; a failure on one rank raises on all, none is left in a collective."""
    if comm is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        return _mesh_arrays(mesh)
    arrays: dict[str, Any] = {}
    local_error = ""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = _mesh_arrays(mesh)
    except Exception as caught:  # re-raised below, on every rank
        local_error = f"{type(caught).__name__}: {caught}"
    reports = comm.allgather((local_error, arrays.get("faces") is not None))
    failed = [f"rank {rank}: {error}" for rank, (error, _) in enumerate(reports) if error]
    if failed:
        raise ValueError(f"VtkHdfWriter mesh: {'; '.join(failed)}")
    # the polyhedron arrays are collective: a piece without polyhedra writes empty ones
    if arrays["faces"] is None and any(has_faces for _, has_faces in reports):
        arrays["faces"] = _face_arrays(None, len(arrays["cell_types"]))
    return arrays


def _checked_field(name: Any, values: Any) -> np.ndarray:
    """``values`` as float rows; raises for a name HDF5 cannot store or a scalar."""
    if not isinstance(name, str):
        raise TypeError(f"field name {name!r} is not a string")
    name.encode()  # a name UTF-8 cannot encode (a lone surrogate) cannot be an HDF5 name
    if not name or name == "." or "/" in name or "\0" in name:
        raise ValueError(f"invalid field name '{name}'")
    array = np.asarray(values, dtype=np.float64, order="C")
    if array.ndim == 0:
        raise ValueError("a field needs one row per point or cell, got a scalar")
    return array


def _step_fields(point_data: Any, cell_data: Any) -> dict[str, dict[str, np.ndarray]]:
    """Each kind's fields as float arrays, sorted by name: the order of the collectives."""
    fields = {}
    for kind, data in (("point", point_data), ("cell", cell_data)):
        arrays = {name: _checked_field(name, values) for name, values in data.items()}
        fields[kind] = dict(sorted(arrays.items()))
    return fields


def _parsed_step(
    time: Any, point_data: Any, cell_data: Any, comm: Any
) -> tuple[float, dict[str, dict[str, np.ndarray]], str]:
    """The step's time, fields and error text; only under MPI is a failure caught."""
    if comm is None:
        return float(time), _step_fields(point_data, cell_data), ""
    try:
        return float(time), _step_fields(point_data, cell_data), ""
    except Exception as caught:  # re-raised after the allgather, on every rank
        return 0.0, {"point": {}, "cell": {}}, str(caught)


def _different_fields_message(names: list[list[tuple[str, str]]]) -> str:
    """The error listing each rank's fields."""
    listed = (
        f"\nrank {rank}:\n" + "".join(f"{kind} {name}\n" for kind, name in rank_names)
        for rank, rank_names in enumerate(names)
    )
    return f"VtkHdfWriter.write: the ranks pass different fields:{''.join(listed)}"


def _check_same_fields(reports: list[tuple[str, list[_FieldLayout]]]) -> None:
    """``ValueError`` if any rank failed or the ranks pass different field names."""
    errors = "".join(f"rank {rank}: {error}; " for rank, (error, _) in enumerate(reports) if error)
    if errors:
        raise ValueError(f"VtkHdfWriter.write: {errors}")
    names = [[(field.kind, field.name) for field in layout] for _, layout in reports]
    if any(other != names[0] for other in names):
        raise ValueError(_different_fields_message(names))


def _agreed_components(per_rank: Sequence[_FieldLayout]) -> tuple[int, ...]:
    """A field's shape after the rows; a rank without rows may pass any shape."""
    label = f"{per_rank[0].kind} data {per_rank[0].name}"
    with_rows = {field.components for field in per_rank if field.rows > 0}
    if len(with_rows) > 1:
        raise ValueError(f"{label}: the ranks' components differ")
    rows = [field.rows for field in per_rank]
    expected = [field.expected_rows for field in per_rank]
    if rows != expected:
        raise ValueError(f"{label}: {rows} rows per part, {expected} expected")
    components = with_rows.pop() if with_rows else per_rank[0].components
    if 0 in components:
        raise ValueError(f"{label}: a component dimension is zero")
    return components


@contextmanager
def _no_cyclic_gc(comm: Any) -> Iterator[None]:
    """Collect on every rank at one point, then keep the collector off during the collectives."""
    if comm is None:
        yield
        return
    # Objects whose finalizers are collective (petsc4py/dolfinx objects, mpi4py communicators)
    # wait in reference cycles for the cyclic collector, which runs whenever an allocation trips
    # it: then on one rank only, possibly inside a collective below, while the other ranks wait
    # there for it, a hang. write() allocates too, so it needs this as much as the constructor.
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _native_writer() -> Any:
    """The compiled writer class; ``RuntimeError`` if this build has none."""
    native = getattr(import_module("neon._neon"), "_VtkHdfWriter", None)
    if native is None:
        raise RuntimeError("VtkHdfWriter needs NeoN built with NeoN_WITH_HDF5=ON")
    return native


class VtkHdfWriter:
    """Write one static mesh and its point and cell data over time to ``path`` (overwritten).

    Use it for a backend's results in ParaView without its own file format; the
    mesh comes as a :class:`MeshExport`. Every :meth:`write` opens, appends to and
    closes the file, so a run that ends without a finalizer leaves a complete file.
    With ``comm`` (an mpi4py communicator) every rank passes its piece, the
    constructor and :meth:`write` are collective and every rank writes its own part
    into the one file, in rank order; ``comm=None`` is serial.

    The file is VTKHDF 2.1 ``UnstructuredGrid`` with ``Steps`` (ParaView >= 5.12): the
    mesh once, one part per MPI rank, then the point and cell data of every time step
    appended. The data of step ``i`` of a field starts at
    ``Steps/PointDataOffsets/<name>[i]`` (``CellDataOffsets``) in ``PointData/<name>``,
    the parts' data one after the other in rank order; the mesh offsets of every step
    are 0. A mesh with polyhedra adds their faces (``FaceConnectivity``,
    ``PolyhedronToFaces`` and their offsets) as VTK 9.7 reads them (ParaView 6.2), and
    the file is version 2.8, the one VTK 9.7's own writer gives them; ParaView 6.0 reads none.

    The mesh and the fields are compressed (shuffle, then deflate at ``compression``,
    1 to 9; 0 stores them as they are): lossless, a third of the size on a CFD mesh.
    ``precision`` stores the fields as ``"f64"`` or ``"f32"``; the mesh stays float64.

    With ``restart_time`` an existing file is continued: its steps after that time
    are dropped and :meth:`write` appends after the rest, for a run restarted from a
    written time; the file must hold the same mesh in the same parts, else
    ``ValueError``. Its fields keep the type and compression they have; only a new
    field takes ``precision`` and ``compression``. Without a file, or without
    ``restart_time``, a new file starts. :attr:`times` are the times of the file's
    steps. Example::

        out = VtkHdfWriter(path, UnstructuredMesh(points, connectivity, offsets, cell_types))
        out.write(0.1, point_data={"T": T}, cell_data={"p": p})
        VtkHdfWriter(path, mesh, restart_time=0.1).times  # [0.1]
    """

    def __init__(
        self,
        path: Path,
        mesh: MeshExport,
        comm: Any = None,
        *,
        restart_time: Optional[float] = None,
        compression: int = 1,
        precision: Precision = "f64",
    ) -> None:
        if precision not in _PRECISION_BITS:
            raise ValueError(f"precision must be one of {list(_PRECISION_BITS)}, not {precision!r}")
        if not 0 <= compression <= 9:
            raise ValueError(f"compression must be a level from 0 (off) to 9, not {compression}")
        native_writer = _native_writer()
        self.path = Path(path)
        self._comm = comm  # the native writer holds its handle, this keeps it valid
        with _no_cyclic_gc(comm):
            arrays = _prepared_mesh(self.path, mesh, comm)
            handle = None if comm is None else comm.py2f()
            self._writer = native_writer(
                str(self.path),
                **arrays,
                restart_time=restart_time,
                compression=compression,
                precision_bits=_PRECISION_BITS[precision],
                comm=handle,
            )
        self._rows = {"point": len(arrays["points"]), "cell": len(arrays["cell_types"])}
        self._components: dict[tuple[str, str], tuple[int, ...]] = {}

    @property
    def times(self) -> list[float]:
        """The times of the file's steps, in order."""
        return list(self._writer.times)

    def write(
        self,
        time: float,
        point_data: Optional[Mapping[str, np.ndarray]] = None,
        cell_data: Optional[Mapping[str, np.ndarray]] = None,
    ) -> None:
        """Append the time step ``time``; every rank passes the same field names."""
        times = self.times  # the file's, so every rank refuses alike
        if times and float(time) <= times[-1]:
            raise ValueError(
                f"VtkHdfWriter.write: time {time} is not after the last step {times[-1]}"
            )
        with _no_cyclic_gc(self._comm):
            value, fields = self._validated(time, point_data or {}, cell_data or {})
            self._writer.write(value, fields["point"], fields["cell"])

    def _validated(
        self, time: Any, point_data: Any, cell_data: Any
    ) -> tuple[float, dict[str, list[tuple[str, np.ndarray, tuple[int, ...]]]]]:
        """The step for the native writer; the same ``ValueError`` on every rank if it is bad."""
        value, fields, error = _parsed_step(time, point_data, cell_data, self._comm)
        layout = [
            _FieldLayout(kind, name, len(array), self._rows[kind], array.shape[1:])
            for kind, arrays in fields.items()
            for name, array in arrays.items()
        ]
        reports = [(error, layout)] if self._comm is None else self._comm.allgather((error, layout))
        _check_same_fields(reports)
        components = self._agreed_step_components(reports)
        return value, {
            kind: [(name, array, components[kind, name]) for name, array in arrays.items()]
            for kind, arrays in fields.items()
        }

    def _agreed_step_components(
        self, reports: list[tuple[str, list[_FieldLayout]]]
    ) -> dict[tuple[str, str], tuple[int, ...]]:
        """Every field's components, which must not change between steps."""
        agreed = {}
        for per_rank in zip(*(layout for _, layout in reports)):
            key = (per_rank[0].kind, per_rank[0].name)
            agreed[key] = _agreed_components(per_rank)
            if self._components.get(key, agreed[key]) != agreed[key]:
                raise ValueError(f"{key[0]} data {key[1]}: components changed between steps")
        self._components.update(agreed)
        return agreed


#: ``"process"``: a file per process; ``"node"``: per node (shared memory); ``k``: per k ranks
Group = Union[Literal["node", "process"], int]
WriterKind = Literal["parallel", "files"]
_T = TypeVar("_T")

_MESH = (  # dataset, dtype
    ("Points", np.float64),
    ("Connectivity", np.int64),
    ("Offsets", np.int64),
    ("Types", np.uint8),
)


def _h5py() -> Any:
    """The ``h5py`` module."""
    import h5py  # noqa: PLC0415 - only the index of VtkHdfFilesWriter needs it

    return h5py


def _split(comm: Any, group: Group) -> Any:
    """The communicator of this rank's group, ranks in world order."""
    if group == "node":
        from mpi4py import MPI  # noqa: PLC0415 - only with a communicator

        return comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
    if group == "process":
        return comm.Split(comm.rank, key=0)
    if isinstance(group, int) and not isinstance(group, bool) and group > 0:
        return comm.Split(comm.rank // group, key=comm.rank)
    raise ValueError(f"group must be 'node', 'process' or a positive int, not {group!r}")


class VtkHdfFilesWriter:
    """Write one static mesh and its point and cell data over time, a file per process group.

    The processes form groups (one per process, one per node, or one per ``k``
    consecutive ranks); each group writes ``<stem>/<stem>_<g>.vtkhdf`` with a
    :class:`VtkHdfWriter` on the group's communicator, one part per member. Rank 0
    writes the index ``path``: also such a file, of all parts, whose arrays are HDF5
    virtual datasets over the group files (sources relative to the index's directory,
    so the directory can move), so ParaView or ``vtkHDFReader`` read it as the one
    file :class:`VtkHdfWriter` would write. The index is rewritten (to a temporary
    file, then renamed) after every step, so all files are valid after every
    :meth:`write`. The constructor and :meth:`write` match :class:`VtkHdfWriter`'s and
    are collective over ``comm`` (``None``: serial, one group file). Its parts are in
    group order, the members of a group in rank order: rank order unless
    ``group="node"`` places ranks round robin. The index needs h5py (serial is enough).
    Example::

        out = VtkHdfFilesWriter(path, mesh, comm, group="node")
        out.write(0.1, point_data={"T": T}, cell_data={"p": p})
    """

    def __init__(
        self, path: Path, mesh: MeshExport, comm: Any = None, *, group: Group = "node"
    ) -> None:
        self.path = Path(path)
        self._comm = comm
        group_comm: Any = None
        self._index = 0
        if comm is not None:
            with _no_cyclic_gc(comm):
                group_comm = _split(comm, group)
                leader = group_comm.bcast(comm.rank, root=0)
                leaders = sorted(set(comm.allgather(leader)))
                self._index = leaders.index(leader)
        stem = self.path.stem
        self.file = self.path.parent / stem / f"{stem}_{self._index}.vtkhdf"
        writer = _on_every_group(comm, lambda: _group_writer(self.file, mesh, group_comm))
        self._writer: VtkHdfWriter = writer
        counts = (
            self._writer._rows["point"],
            self._writer._rows["cell"],
            len(np.asarray(mesh.connectivity())),
        )
        # per group (in group order), the counts (points, cells, connectivity ids) per part
        self._groups: list[list[tuple[int, int, int]]] = [[counts]]
        if comm is not None:
            with _no_cyclic_gc(comm):
                mine = group_comm.gather(counts, root=0)
                groups = comm.gather(mine, root=0)
            self._groups = [g for g in groups or [] if g is not None]
        self._fields: dict[str, dict[str, tuple[int, ...]]] = {"point": {}, "cell": {}}
        self._times: list[float] = []
        if self._groups:
            self._write_index()

    def write(
        self,
        time: float,
        point_data: Optional[Mapping[str, np.ndarray]] = None,
        cell_data: Optional[Mapping[str, np.ndarray]] = None,
    ) -> None:
        """Append the time step ``time``; every rank passes the same field names."""
        _on_every_group(self._comm, lambda: self._writer.write(time, point_data, cell_data))
        if self._groups:
            self._times.append(float(time))
            components = self._writer._components
            for kind, data in (("point", point_data or {}), ("cell", cell_data or {})):
                self._fields[kind] = {name: components[kind, name] for name in sorted(data)}
            self._write_index()

    def _write_index(self) -> None:
        """Rewrite the index over the group files (rank 0): a temporary file, then renamed."""
        h5py = _h5py()
        stem = self.path.stem
        sources = [f"{stem}/{stem}_{g}.vtkhdf" for g in range(len(self._groups))]
        counts = np.array([c for g in self._groups for c in g], dtype=np.int64).reshape(-1, 3)
        rows = self._index_rows()
        temporary = self.path.with_name(self.path.name + ".tmp")
        with h5py.File(temporary, "w") as f:
            root = _root(f)
            _write_index_mesh(root, sources, counts, rows)
            steps = self._write_index_steps(root, len(counts))
            self._write_index_data(root, steps, sources, rows)
        os.replace(temporary, self.path)

    def _index_rows(self) -> dict[str, list[int]]:
        """Per group: the rows of its mesh arrays, of its point and cell data per step too."""
        rows = {
            "Points": [sum(c[0] for c in g) for g in self._groups],
            "Types": [sum(c[1] for c in g) for g in self._groups],
            "Connectivity": [sum(c[2] for c in g) for g in self._groups],
        }
        rows["Offsets"] = [r + len(g) for r, g in zip(rows["Types"], self._groups)]
        return rows

    def _write_index_steps(self, root: Any, parts: int) -> Any:
        """The index's ``Steps``: each step's time and ``parts`` parts, all at offset 0."""
        n_steps = len(self._times)
        steps = root.create_group("Steps")
        steps.attrs["NSteps"] = n_steps
        if n_steps:
            steps.create_dataset("Values", data=np.array(self._times))
            steps.create_dataset("NumberOfParts", data=np.full(n_steps, parts))
            for name in ("PartOffsets", "PointOffsets", "CellOffsets"):
                steps.create_dataset(name, data=np.zeros(n_steps, dtype=np.int64))
            steps.create_dataset("ConnectivityIdOffsets", data=np.zeros((n_steps, 1), np.int64))
        return steps

    def _write_index_data(
        self, root: Any, steps: Any, sources: list[str], rows: dict[str, list[int]]
    ) -> None:
        """The index's point and cell data over the group files', with their step offsets."""
        n_steps = len(self._times)
        for kind, rows_per_step in (("point", rows["Points"]), ("cell", rows["Types"])):
            group = f"{kind.capitalize()}Data"
            data = root.create_group(group)
            offsets = steps.create_group(f"{group}Offsets")
            for name, tail in self._fields[kind].items():
                array = _VirtualArray(f"{group}/{name}", rows_per_step, tail, float, n_steps)
                _virtual(data, sources, array)
                offsets.create_dataset(name, data=np.arange(n_steps) * sum(rows_per_step))


def _group_writer(path: Path, mesh: MeshExport, group_comm: Any) -> VtkHdfWriter:
    """The group's writer; ``ValueError`` for polyhedra, which the index does not map."""
    if mesh.polyhedron_faces() is not None:
        raise ValueError("VtkHdfFilesWriter: a mesh with polyhedra needs VtkHdfWriter")
    return VtkHdfWriter(path, mesh, group_comm)


def _write_index_mesh(
    root: Any, sources: list[str], counts: np.ndarray, rows: dict[str, list[int]]
) -> None:
    """The index's mesh: the parts' counts, its arrays over the group files'."""
    for i, name in enumerate(("NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds")):
        root.create_dataset(name, data=counts[:, i])
    for name, dtype in _MESH:
        points_tail: tuple[int, ...] = (3,) if name == "Points" else ()
        _virtual(root, sources, _VirtualArray(name, rows[name], points_tail, dtype, 1))


def _on_every_group(comm: Any, call: Callable[[], _T]) -> _T:
    """``call()`` (collective within a group); a group's error raises on every rank."""
    # so the other groups do not wait for the failed one in the next collective over comm
    if comm is None:
        return call()
    result: Optional[_T] = None
    local_error = ""
    try:
        result = call()
    except Exception as caught:  # re-raised below, on every rank
        local_error = f"{type(caught).__name__}: {caught}"
    with _no_cyclic_gc(comm):
        errors = comm.allgather(local_error)
    failed = sorted({error for error in errors if error})
    if failed:
        raise ValueError(f"VtkHdfFilesWriter: {'; '.join(failed)}")
    return result  # type: ignore[return-value]


def _root(f: Any) -> Any:
    """The ``VTKHDF`` group of the new file ``f``, an unstructured grid's."""
    root = f.create_group("VTKHDF")
    root.attrs["Version"] = (2, 1)
    kind = "UnstructuredGrid"
    root.attrs.create("Type", np.bytes_(kind), dtype=f"S{len(kind)}")
    return root


class _VirtualArray(NamedTuple):
    """An index array: ``steps`` blocks of the groups' ``rows`` each, of ``VTKHDF/<path>``."""

    path: str
    rows: list[int]
    tail: tuple[int, ...]
    dtype: Any
    steps: int


def _virtual(parent: Any, sources: list[str], array: _VirtualArray) -> None:
    """``array`` in ``parent``, block ``i`` of group ``g`` from ``sources[g]``'s ``i * rows[g]``."""
    h5py = _h5py()
    path, rows, tail, dtype, n_steps = array
    name = path.rsplit("/", 1)[-1]
    total = sum(rows)
    shape = (n_steps * total, *tail)
    if total == 0 or n_steps == 0:
        parent.create_dataset(name, shape=shape, dtype=dtype)
        return
    layout = h5py.VirtualLayout(shape=shape, dtype=dtype)
    start = 0
    for source, n in zip(sources, rows):
        if n:
            source_shape = (n_steps * n, *tail)
            virtual = h5py.h5s.create_simple(shape)
            # every step's block of this group: n rows at stride total, starting at start
            virtual.select_hyperslab(
                (start, *(0 for _ in tail)), (n_steps, *(1 for _ in tail)),
                stride=(total, *(1 for _ in tail)), block=(n, *tail),
            )  # fmt: skip
            src = h5py.h5s.create_simple(source_shape)
            layout.dcpl.set_virtual(virtual, source.encode(), f"VTKHDF/{path}".encode(), src)
        start += n
    parent.create_virtual_dataset(name, layout)


def vtkhdf_writer(
    path: Path,
    mesh: MeshExport,
    comm: Any = None,
    kind: WriterKind = "parallel",
    group: Group = "node",
) -> Union[VtkHdfWriter, VtkHdfFilesWriter]:
    """The VTKHDF writer of ``kind``: one file, or a file per process group and an index.

    ``"parallel"``: :class:`VtkHdfWriter`, one file (``group`` unused); ``"files"``:
    :class:`VtkHdfFilesWriter`, a file per ``group`` and the index ``path``. For a caller
    that leaves the choice to its configuration; else construct the writer itself.
    Example::

        out = vtkhdf_writer(path, mesh, comm, kind="files", group="node")
    """
    if kind == "parallel":
        return VtkHdfWriter(path, mesh, comm)
    if kind == "files":
        return VtkHdfFilesWriter(path, mesh, comm, group=group)
    raise ValueError(f"VTKHDF writer kind must be 'parallel' or 'files', not {kind!r}")
