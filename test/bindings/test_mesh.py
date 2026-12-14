# SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

import neon


def test_mesh_imports():
    assert hasattr(neon, 'BoundaryMesh')
    assert hasattr(neon, 'UnstructuredMesh')
    assert hasattr(neon, 'create_single_cell_mesh')
    assert hasattr(neon, 'create_1d_uniform_mesh')


def test_single_cell_mesh(executor):
    name, exec = executor
    mesh = neon.create_single_cell_mesh(exec)

    assert mesh.n_cells() == 1
    assert mesh.n_boundaries() == 4  # left, top, right, bottom
    assert mesh.n_boundary_faces() > 0
    assert mesh.cell_volumes.size() == 1
    assert mesh.cell_centers.size() == 1
    assert mesh.boundary_mesh().face_owners().size() > 0


def test_1d_uniform_mesh(executor):
    name, exec = executor
    n_cells = 10
    mesh = neon.create_1d_uniform_mesh(exec, n_cells, 1.0)

    assert mesh.n_cells() == n_cells
    assert mesh.n_internal_faces() == n_cells - 1
    assert mesh.n_total_faces() > 0
    assert mesh.cell_volumes.size() == n_cells
    assert mesh.cell_centers.size() == n_cells
    assert mesh.face_neighbors.size() == mesh.n_internal_faces()


def test_mesh_geometry(executor):
    name, exec = executor
    mesh = neon.create_single_cell_mesh(exec)

    assert mesh.points.size() > 0
    assert mesh.cell_volumes.size() == mesh.n_cells()
    assert mesh.cell_centers.size() == mesh.n_cells()


def test_mesh_topology(executor):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 5, 1.0)

    assert mesh.face_neighbors.size() == mesh.n_internal_faces()
    assert mesh.boundary_mesh().face_owners().size() > 0


def test_boundary_mesh_fields(executor):
    name, exec = executor
    mesh = neon.create_single_cell_mesh(exec)
    bm = mesh.boundary_mesh()
    n_bfaces = mesh.n_boundary_faces()

    # check all boundary fields are accessible and sized correctly
    assert bm.face_owners().size() == n_bfaces
    assert bm.face_centers().size() == n_bfaces
    assert bm.face_normals().size() == n_bfaces
    bm.owner_cell_centers()
    bm.face_areas()
    bm.face_unit_normals()
    bm.delta()
    bm.weights()
    bm.delta_coeffs()
    bm.offset()


def test_2d_uniform_mesh(executor):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2, 6.0, 8.0)

    assert mesh.n_cells() == 6
    assert mesh.n_internal_faces() == 2 * 2 + 3 * 1
    assert mesh.n_boundaries() == 4
    assert mesh.n_boundary_faces() == 2 * 2 + 2 * 3
    np.testing.assert_allclose(np.asarray(mesh.cell_volumes.copy_to_host()), 8.0, rtol=1e-12)
    centers = np.asarray(mesh.cell_centers.copy_to_host())
    np.testing.assert_allclose(np.unique(centers[:, 0].round(9)), [1.0, 3.0, 5.0], rtol=1e-12)
    np.testing.assert_allclose(np.unique(centers[:, 1].round(9)), [2.0, 6.0], rtol=1e-12)


def test_3d_uniform_mesh(executor):
    name, exec = executor
    mesh = neon.create_3d_uniform_mesh(exec, 4, 3, 2, Lx=4.0, Ly=6.0, Lz=8.0)

    assert mesh.n_cells() == 24
    assert mesh.n_boundaries() == 6
    assert mesh.n_boundary_faces() == 2 * (3 * 2 + 4 * 2 + 4 * 3)
    np.testing.assert_allclose(np.asarray(mesh.cell_volumes.copy_to_host()), 8.0, rtol=1e-12)
    centers = np.asarray(mesh.cell_centers.copy_to_host())
    np.testing.assert_allclose(np.unique(centers[:, 2].round(9)), [2.0, 6.0], rtol=1e-12)


def test_uniform_mesh_without_cells_raises(executor):
    with pytest.raises(RuntimeError, match="positive"):
        neon.create_2d_uniform_mesh(executor[1], 3, 0)
