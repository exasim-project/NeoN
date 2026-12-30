# SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

import gc

import pytest

import neon


def test_scalar_surface_field_and_bcs(executor):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    bcs = neon.create_calculated_surface_bcs_scalar(mesh)
    assert len(bcs) == mesh.n_boundaries()

    field = neon.ScalarSurfaceField(exec, "phi", mesh)
    assert field.size() == mesh.n_internal_faces()

    neon.fill(field.internal_vector(), 1.0)
    assert neon.equal(field.internal_vector(), 1.0)


def test_vec3_surface_field_arithmetic(executor):
    """scalar * Vec3 (all three spellings), Vec3 + Vec3 and Vec3 - Vec3.

    Only the internal values are checked: VectorSurfaceField exposes no boundary accessor
    to Python. The 1D mesh has internal faces, so the internal-face kernels run.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    n_faces = mesh.n_internal_faces()
    assert n_faces > 0

    s = neon.ScalarSurfaceField(exec, "s", mesh)
    a = neon.VectorSurfaceField(exec, "a", mesh)
    b = neon.VectorSurfaceField(exec, "b", mesh)
    neon.fill(s.internal_vector(), 2.0)
    neon.fill(a.internal_vector(), neon.Vec3(1.0, 2.0, 3.0))
    neon.fill(b.internal_vector(), neon.Vec3(0.5, 0.5, 0.5))

    def values(field):
        return np.asarray(field.internal_vector().copy_to_host())

    def expect(field, vec3):
        assert isinstance(field, neon.VectorSurfaceField)
        np.testing.assert_allclose(values(field), np.tile(vec3, (n_faces, 1)))

    expect(s * a, [2.0, 4.0, 6.0])  # ScalarSurfaceField.__mul__(VectorSurfaceField)
    expect(a * s, [2.0, 4.0, 6.0])  # VectorSurfaceField.__mul__(ScalarSurfaceField)
    expect(a.__rmul__(s), [2.0, 4.0, 6.0])
    expect(a + b, [1.5, 2.5, 3.5])
    expect(a - b, [0.5, 1.5, 2.5])

    # the operands are left untouched
    expect(a, [1.0, 2.0, 3.0])
    expect(b, [0.5, 0.5, 0.5])
    np.testing.assert_allclose(values(s), 2.0)


def test_vec3_surface_field_arithmetic_rejects_mismatched_operands(executor):
    """Operands on different meshes are refused rather than combined element by element."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    other_mesh = neon.create_1d_uniform_mesh(exec, 6)

    a = neon.VectorSurfaceField(exec, "a", mesh)
    c = neon.VectorSurfaceField(exec, "c", other_mesh)
    s_other = neon.ScalarSurfaceField(exec, "s", other_mesh)

    with pytest.raises(ValueError):
        a + c
    with pytest.raises(ValueError):
        a - c
    with pytest.raises(ValueError):
        s_other * a


def _surface_bc(mesh, patch, bc_type, value=None):
    d = neon.Dictionary()
    d.insert_string("type", bc_type)
    if isinstance(value, neon.Vec3):
        d.insert_vec3("fixedValue", value)
        return neon.VectorSurfaceBoundary(mesh, d, patch)
    if value is not None:
        d.insert_double("fixedValue", value)
    return neon.ScalarSurfaceBoundary(mesh, d, patch)


def test_vector_surface_field_with_fixed_value_bcs(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    bcs = [
        _surface_bc(mesh, 0, "fixedValue", neon.Vec3(1.0, 2.0, 3.0)),
        _surface_bc(mesh, 1, "fixedValue", neon.Vec3(4.0, 5.0, 6.0)),
    ]
    field = neon.VectorSurfaceField(exec, "Uf", mesh, bcs)
    neon.fill(field.internal_vector(), neon.Vec3(0.0, 0.0, 0.0))
    field.correct_boundary_conditions()

    boundary = np.asarray(field.boundary_data_value().copy_to_host())
    np.testing.assert_allclose(boundary, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_scalar_surface_field_with_fixed_value_bcs(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    bcs = [_surface_bc(mesh, 0, "fixedValue", 1.0), _surface_bc(mesh, 1, "fixedValue", 2.0)]
    field = neon.ScalarSurfaceField(exec, "phi", mesh, bcs)
    neon.fill(field.internal_vector(), 0.0)
    field.correct_boundary_conditions()

    assert np.allclose(np.asarray(field.boundary_data_value().copy_to_host()), [1.0, 2.0])
    assert field.exec().name() == exec.name()


def test_mag_sf_has_the_areas_of_internal_and_boundary_faces(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    # the faces normal to x, y and z have different areas: 6, 12 and 2
    mesh = neon.create_3d_uniform_mesh(exec, 4, 3, 2, Lx=8.0, Ly=3.0, Lz=12.0)

    mag_sf = neon.mag_sf(mesh)

    assert isinstance(mag_sf, neon.ScalarSurfaceField)
    assert mag_sf.name == "magSf"
    internal = np.asarray(mag_sf.internal_vector().copy_to_host())
    boundary = np.asarray(mag_sf.boundary_data_value().copy_to_host())
    assert internal.size == mesh.n_internal_faces()
    n_x, n_y, n_z = 3 * 3 * 2, 4 * 2 * 2, 4 * 3 * 1
    expected = [6.0] * n_x + [12.0] * n_y + [2.0] * n_z
    np.testing.assert_allclose(np.sort(internal), np.sort(expected), rtol=1e-12)
    # patches x = 0, x = Lx, y = 0, y = Ly, z = 0, z = Lz
    expected = [6.0] * (2 * 6) + [12.0] * (2 * 8) + [2.0] * (2 * 12)
    np.testing.assert_allclose(boundary, expected, rtol=1e-12)
    # face by face the length of the area vector
    normals = np.asarray(mesh.face_normals.copy_to_host())[: internal.size]
    np.testing.assert_allclose(internal, np.linalg.norm(normals, axis=1), rtol=1e-12)


def test_mag_sf_takes_the_boundary_faces_from_the_boundary_mesh(executor):
    """An OpenFOAM mesh lists more faces in face_areas than the field has, e.g. of empty patches."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    m = neon.create_1d_uniform_mesh(exec, 3)
    b = m.boundary_mesh()
    boundary_mesh = neon.BoundaryMesh(
        exec,
        b.face_owners(),
        b.face_centers(),
        b.owner_cell_centers(),
        b.face_normals(),
        neon.ScalarVector(exec, [7.0, 8.0]),
        b.face_unit_normals(),
        b.delta(),
        b.weights(),
        b.delta_coeffs(),
        b.offset(),
        0,
        [],
    )
    mesh = neon.UnstructuredMesh(
        m.points,
        m.cell_volumes,
        m.cell_centers,
        m.face_normals,
        m.face_centers,
        neon.ScalarVector(exec, [1.0, 2.0, 50.0, 51.0, 7.0, 8.0]),
        m.face_owners,
        m.face_neighbors,
        boundary_mesh,
    )

    mag_sf = neon.mag_sf(mesh)

    np.testing.assert_array_equal(
        np.asarray(mag_sf.internal_vector().copy_to_host()), [1.0, 2.0]
    )
    np.testing.assert_array_equal(
        np.asarray(mag_sf.boundary_data_value().copy_to_host()), [7.0, 8.0]
    )


def test_mag_sf_keeps_the_mesh_alive(executor):
    mag_sf = neon.mag_sf(neon.create_2d_uniform_mesh(executor[1], 3, 2))
    gc.collect()
    assert mag_sf.mesh().n_cells() == 6
