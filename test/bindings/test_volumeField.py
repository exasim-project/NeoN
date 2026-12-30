# SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

import gc

import pytest

import neon


def test_scalar_volume_field_and_bcs(executor):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    bcs = neon.create_calculated_volume_bcs_scalar(mesh)
    assert len(bcs) == mesh.n_boundaries()

    field = neon.ScalarVolumeField(exec, "p", mesh)
    assert field.size() == mesh.n_cells()

    neon.fill(field.internal_vector(), 2.0)
    assert neon.equal(field.internal_vector(), 2.0)



def _fixed_value(mesh, patch, value):
    d = neon.Dictionary()
    d.insert_string("type", "fixedValue")
    d.insert_double("fixedValue", value)
    return neon.ScalarVolumeBoundary(mesh, d, patch)


def test_scalar_volume_field_with_fixed_value_bcs(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    bcs = [_fixed_value(mesh, 0, 1.0), _fixed_value(mesh, 1, 2.0)]
    assert [bc.patch_id() for bc in bcs] == [0, 1]

    field = neon.ScalarVolumeField(exec, "T", mesh, bcs)
    neon.fill(field.internal_vector(), 0.0)
    field.correct_boundary_conditions()

    assert np.allclose(np.asarray(field.boundary_data_value().copy_to_host()), [1.0, 2.0])
    assert field.exec().name() == exec.name()


def test_vector_volume_field_with_fixed_value_bcs(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    bcs = []
    for patch, value in enumerate([neon.Vec3(1.0, 2.0, 3.0), neon.Vec3(4.0, 5.0, 6.0)]):
        d = neon.Dictionary()
        d.insert_string("type", "fixedValue")
        d.insert_vec3("fixedValue", value)
        bcs.append(neon.VectorVolumeBoundary(mesh, d, patch))
    field = neon.VectorVolumeField(exec, "U", mesh, bcs)
    neon.fill(field.internal_vector(), neon.Vec3(0.0, 0.0, 0.0))
    field.correct_boundary_conditions()

    boundary = np.asarray(field.boundary_data_value().copy_to_host())
    np.testing.assert_allclose(boundary, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_volume_boundary_rejects_invalid_input(executor):
    """The C++ validation error arrives as a Python exception."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)  # two patches

    d = neon.Dictionary()
    d.insert_string("type", "calculated")
    with pytest.raises(RuntimeError, match="invalid patch id"):
        neon.ScalarVolumeBoundary(mesh, d, 2)


def test_field_keeps_mesh_alive(executor):
    """A field returned from a function keeps working after its mesh went out of scope."""
    np = pytest.importorskip("numpy")
    name, exec = executor

    def make_field():
        mesh = neon.create_1d_uniform_mesh(exec, 4)
        # fixedGradient keeps a reference to the mesh
        d = neon.Dictionary()
        d.insert_string("type", "fixedGradient")
        d.insert_double("fixedGradient", 2.0)
        bcs = [neon.ScalarVolumeBoundary(mesh, d, 0), _fixed_value(mesh, 1, 3.0)]
        return neon.ScalarVolumeField(exec, "T", mesh, bcs)

    field = make_field()
    gc.collect()

    assert field.mesh().n_cells() == 4
    neon.fill(field.internal_vector(), 1.0)
    field.correct_boundary_conditions()
    # T_b = T_P + gradient * dx / 2
    boundary = np.asarray(field.boundary_data_value().copy_to_host())
    np.testing.assert_allclose(boundary, [1.0 + 2.0 * 0.125, 3.0])


def _filled(exec, mesh, value):
    """A scalar volume field of the given uniform value (helper for the op tests)."""
    field = neon.ScalarVolumeField(exec, "f", mesh)
    neon.fill(field.internal_vector(), value)
    return field


def _values(field):
    """The field's internal values as a host NumPy array (works on any executor)."""
    np = pytest.importorskip("numpy")
    return np.asarray(field.internal_vector().copy_to_host())


def test_scalar_field_elementwise_operators(executor):
    """The on-device elementwise operators the turbulence closures need.

    These are elementwise Kokkos kernels, so the assertions hold on every executor
    (serial / cpu / gpu) the fixture parameterises — i.e. the Spalart-Allmaras maths
    (chi/fv1/fv2/Stilda/r/g/fw) can be authored as field ops that run on-device.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 8)

    a = _filled(exec, mesh, 3.0)
    b = _filled(exec, mesh, 5.0)

    # power: integer, square-root and a fractional exponent (the fw (...)^(1/6) case)
    assert np.allclose(_values(a**3.0), 27.0)
    assert np.allclose(_values(_filled(exec, mesh, 16.0) ** 0.5), 4.0)
    assert np.allclose(_values(_filled(exec, mesh, 64.0) ** (1.0 / 6.0)), 2.0)

    # elementwise max / min against another field and against a scalar
    assert np.allclose(_values(neon.field_max(a, b)), 5.0)
    assert np.allclose(_values(neon.field_min(a, b)), 3.0)
    assert np.allclose(_values(neon.field_max(a, 4.0)), 4.0)
    assert np.allclose(_values(neon.field_min(a, 1.0)), 1.0)

    # reflected scalar-op-field and negation
    assert np.allclose(_values(10.0 - a), 7.0)  # __rsub__
    assert np.allclose(_values(12.0 / a), 4.0)  # __rtruediv__
    assert np.allclose(_values(a - 1.0), 2.0)  # __sub__ (field - scalar)
    assert np.allclose(_values(-a), -3.0)  # __neg__

    # tanh / sqrt (kOmegaSST blending F1/F2 = tanh(...), sqrt(k) arguments)
    assert np.allclose(_values(neon.sqrt(_filled(exec, mesh, 9.0))), 3.0)
    assert np.allclose(_values(neon.tanh(_filled(exec, mesh, 0.0))), 0.0)
    assert np.allclose(_values(neon.tanh(a)), np.tanh(3.0))

    # a small chained expression like a closure would write it stays on-device
    chi = _filled(exec, mesh, 2.0)
    fv1 = chi**3 / (chi**3 + 7.1**3)  # SA fv1(chi)
    assert np.allclose(_values(fv1), 8.0 / (8.0 + 7.1**3))


def test_scalar_field_operators_evaluate_boundaries(executor):
    """Field maths evaluates boundary values too, not just the internal field.

    A closure's ``nut = Cmu k^2/epsilon`` boundary values feed the momentum wall
    fluxes (dev2 stress, nuEff laplacian) — internal-only maths would leave them
    stale at their on-disk values.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 8)

    def filled(value_internal, value_boundary):
        field = neon.ScalarVolumeField(exec, "f", mesh)
        neon.fill(field.internal_vector(), value_internal)
        neon.fill(field.boundary_data_value(), value_boundary)
        return field

    def boundary(field):
        return np.asarray(field.boundary_data_value().copy_to_host())

    a = filled(3.0, 30.0)
    b = filled(5.0, 50.0)

    assert np.allclose(boundary(a * b), 1500.0)
    assert np.allclose(boundary(a + b), 80.0)
    assert np.allclose(boundary(b / a), 5.0 / 3.0)
    assert np.allclose(boundary(a - 1.0), 29.0)
    assert np.allclose(boundary(2.0 * a), 60.0)
    assert np.allclose(boundary(-a), -30.0)
    assert np.allclose(boundary(a**2.0), 900.0)
    assert np.allclose(boundary(neon.field_max(a, 40.0)), 40.0)
    assert np.allclose(boundary(neon.field_min(a, b)), 30.0)
    assert np.allclose(boundary(neon.sqrt(filled(9.0, 900.0))), 30.0)
    assert np.allclose(boundary(neon.tanh(filled(0.0, 0.0))), 0.0)

    # assign copies boundary values too (mirrors the C++ = operator)
    target = filled(0.0, 0.0)
    target.assign(a * b)
    assert np.allclose(_values(target), 15.0)
    assert np.allclose(boundary(target), 1500.0)

def test_field_field_operators_reject_mismatched_meshes(executor):
    """Field-field maths validates its operands instead of reading out of bounds.

    The kernels iterate over the LEFT operand's size and index the right one directly, so a
    mismatch used to be an out-of-bounds device read rather than a Python-level error.
    """
    name, exec = executor
    mesh_a = neon.create_1d_uniform_mesh(exec, 4)
    mesh_b = neon.create_1d_uniform_mesh(exec, 8)

    a = _filled(exec, mesh_a, 2.0)
    b = _filled(exec, mesh_b, 3.0)

    for op in (
        lambda: a * b,
        lambda: a / b,
        lambda: a + b,
        lambda: a - b,
        lambda: neon.field_max(a, b),
        lambda: neon.field_min(a, b),
        lambda: a.assign(b),
    ):
        with pytest.raises(ValueError):
            op()

    # Same size but a different mesh object is still rejected: element i is a different cell.
    mesh_c = neon.create_1d_uniform_mesh(exec, 4)
    c = _filled(exec, mesh_c, 3.0)
    with pytest.raises(ValueError):
        a * c


def test_surface_field_operators_reject_mismatched_meshes(executor):
    """The scalar SurfaceField binary operators validate their operands too."""
    name, exec = executor
    mesh_a = neon.create_1d_uniform_mesh(exec, 4)
    mesh_b = neon.create_1d_uniform_mesh(exec, 8)

    a = neon.ScalarSurfaceField(exec, "a", mesh_a)
    b = neon.ScalarSurfaceField(exec, "b", mesh_b)
    neon.fill(a.internal_vector(), 2.0)
    neon.fill(b.internal_vector(), 3.0)

    for op in (lambda: a + b, lambda: a - b, lambda: a * b, lambda: a.assign(b)):
        with pytest.raises(ValueError):
            op()

    # The scalar overloads still broadcast.
    assert isinstance(2.0 * a, neon.ScalarSurfaceField)


def test_vec3_field_cross(executor):
    """Element-wise cross product, the frame-acceleration term's building block.

    A Kokkos kernel, so the assertions hold on every executor. Only the internal
    values are checked because ``VectorVolumeField`` exposes no boundary
    accessor to Python; ``cross`` covers the boundary the same way.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    omega = neon.VectorVolumeField(exec, "omega", mesh)
    velocity = neon.VectorVolumeField(exec, "U", mesh)
    neon.fill(omega.internal_vector(), neon.Vec3(0.0, 0.0, 5.0))
    neon.fill(velocity.internal_vector(), neon.Vec3(1.0, 2.0, 3.0))

    # (0,0,5) x (1,2,3) = (-10, 5, 0)
    result = np.asarray(neon.cross(omega, velocity).internal_vector().copy_to_host())
    assert result.shape == (mesh.n_cells(), 3)
    np.testing.assert_allclose(result, np.tile([-10.0, 5.0, 0.0], (mesh.n_cells(), 1)))

    # anticommutative, and the operands are left untouched
    flipped = np.asarray(neon.cross(velocity, omega).internal_vector().copy_to_host())
    np.testing.assert_allclose(flipped, -result)
    np.testing.assert_allclose(
        np.asarray(omega.internal_vector().copy_to_host()),
        np.tile([0.0, 0.0, 5.0], (mesh.n_cells(), 1)),
    )


def test_vec3_field_mag_sqr(executor):
    """Elementwise magSqr(U) -> scalar VolumeField, the kinetic-energy term's
    building block (2*K = magSqr(U)).

    A Kokkos kernel, so the assertions hold on every executor. Only the internal
    values are checked, mirroring test_vec3_field_cross: VectorVolumeField exposes
    no boundary accessor to Python.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)

    velocity = neon.VectorVolumeField(exec, "U", mesh)
    neon.fill(velocity.internal_vector(), neon.Vec3(1.0, 2.0, 3.0))

    # |U|^2 = 1^2 + 2^2 + 3^2 = 14
    result = neon.mag_sqr(velocity)
    assert isinstance(result, neon.ScalarVolumeField)
    values = np.asarray(result.internal_vector().copy_to_host())
    assert values.shape == (mesh.n_cells(),)
    np.testing.assert_allclose(values, 14.0)

    # A different field gives a different result (catches a kernel that always
    # returns a constant), and the operand itself is left untouched.
    omega = neon.VectorVolumeField(exec, "omega", mesh)
    neon.fill(omega.internal_vector(), neon.Vec3(0.0, 0.0, 5.0))
    np.testing.assert_allclose(
        np.asarray(neon.mag_sqr(omega).internal_vector().copy_to_host()), 25.0
    )
    np.testing.assert_allclose(
        np.asarray(velocity.internal_vector().copy_to_host()),
        np.tile([1.0, 2.0, 3.0], (mesh.n_cells(), 1)),
    )


def test_set_patch_fixed_values_drives_the_laplacian(executor):
    """Per-face Dirichlet values imposed from Python reach the implicit laplacian.

    On a 4-cell unit 1-D mesh the boundary face sits half a cell from its owner, so its
    delta coefficient is 2 * 4 = 8: a fixed value T_b on the last patch adds -8 to that
    cell's diagonal and -8 * T_b to its rhs. The default ``calculated`` patch keeps the
    value through correct_boundary_conditions().
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    T = neon.ScalarVolumeField(exec, "T", mesh)
    gamma = neon.ScalarSurfaceField(exec, "gamma", mesh)
    neon.fill(gamma.internal_vector(), 1.0)
    neon.fill(gamma.boundary_data_value(), 1.0)
    laplacian_schemes = neon.Dictionary()
    laplacian_schemes.insert_token_list(
        "laplacian(gamma,T)", neon.TokenList(["Gauss", "linear", "uncorrected"])
    )
    schemes = neon.Dictionary()
    schemes.insert_dict("laplacianSchemes", laplacian_schemes)

    def assemble():
        eqn = neon.imp.laplacian(gamma, T) + neon.imp.laplacian(gamma, T)
        eqn.read(schemes)
        values, rhs = neon.assemble_spatial(eqn, mesh)
        return np.array(values), np.array(rhs)

    values_before, rhs_before = assemble()
    T.set_patch_fixed_values(1, np.array([5.0]))
    T.correct_boundary_conditions()
    values_after, rhs_after = assemble()

    # Two identical laplacian terms, so each change is doubled.
    assert values_after[-1] - values_before[-1] == pytest.approx(2 * -8.0)
    assert rhs_after - rhs_before == pytest.approx([0.0, 0.0, 0.0, 2 * -8.0 * 5.0])
    boundary = np.asarray(T.boundary_data_value().copy_to_host())
    assert boundary[1] == pytest.approx(5.0)


def test_set_patch_fixed_values_rejects_a_wrong_size(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4, 1.0)
    T = neon.ScalarVolumeField(exec, "T", mesh)

    with pytest.raises(ValueError, match="2 values but patch 1 has 1 faces"):
        T.set_patch_fixed_values(1, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="patch id out of range"):
        T.set_patch_fixed_values(2, np.array([1.0]))


def test_scalar_field_sqr_and_min_max_aliases(executor):
    """``sqr`` squares internal and boundary values; ``min`` / ``max`` match ``field_min`` / ``field_max``."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    a = _filled(exec, mesh, 3.0)
    neon.fill(a.boundary_data_value(), 30.0)
    b = _filled(exec, mesh, 5.0)
    neon.fill(b.boundary_data_value(), 50.0)

    squared = neon.sqr(a)

    np.testing.assert_allclose(_values(squared), 9.0)
    np.testing.assert_allclose(np.asarray(squared.boundary_data_value().copy_to_host()), 900.0)
    np.testing.assert_allclose(_values(neon.max(a, b)), 5.0)
    np.testing.assert_allclose(_values(neon.min(a, b)), 3.0)
    np.testing.assert_allclose(_values(neon.max(a, 4.0)), 4.0)
    np.testing.assert_allclose(_values(neon.min(a, 1.0)), 1.0)


def test_vec3_field_mag(executor):
    """``mag`` of a Vec3 field is a scalar field, on internal and boundary values."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    velocity = neon.VectorVolumeField(exec, "U", mesh)
    neon.fill(velocity.internal_vector(), neon.Vec3(2.0, 3.0, 6.0))
    neon.fill(velocity.boundary_data_value(), neon.Vec3(0.0, 3.0, 4.0))

    result = neon.mag(velocity)

    assert isinstance(result, neon.ScalarVolumeField)
    np.testing.assert_allclose(_values(result), 7.0)
    np.testing.assert_allclose(np.asarray(result.boundary_data_value().copy_to_host()), 5.0)


def test_vec3_field_velocity_corrector(executor):
    """``hByA - rAU * gradP`` on Vec3 fields, on internal and boundary values.

    The velocity corrector U = HbyA - rAU*grad(p) written as field maths: a scalar
    field scales a Vec3 field and two Vec3 fields subtract.
    """
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    h_by_a = neon.VectorVolumeField(exec, "HbyA", mesh)
    neon.fill(h_by_a.internal_vector(), neon.Vec3(1.0, 2.0, 3.0))
    neon.fill(h_by_a.boundary_data_value(), neon.Vec3(10.0, 20.0, 30.0))
    r_au = _filled(exec, mesh, 0.5)
    neon.fill(r_au.boundary_data_value(), 2.0)
    grad_p = neon.VectorVolumeField(exec, "gradP", mesh)
    neon.fill(grad_p.internal_vector(), neon.Vec3(2.0, 0.0, -4.0))
    neon.fill(grad_p.boundary_data_value(), neon.Vec3(1.0, 1.0, 1.0))

    result = h_by_a - r_au * grad_p

    assert isinstance(result, neon.VectorVolumeField)
    np.testing.assert_allclose(
        np.asarray(result.internal_vector().copy_to_host()),
        np.tile([0.0, 2.0, 5.0], (mesh.n_cells(), 1)),
    )
    np.testing.assert_allclose(
        np.asarray(result.boundary_data_value().copy_to_host()),
        np.tile([8.0, 18.0, 28.0], (2, 1)),
    )


def test_vec3_field_assign_rejects_another_mesh(executor):
    name, exec = executor
    field = neon.VectorVolumeField(exec, "U", neon.create_1d_uniform_mesh(exec, 4))
    other = neon.VectorVolumeField(exec, "V", neon.create_1d_uniform_mesh(exec, 6))

    with pytest.raises(ValueError, match="same mesh"):
        field.assign(other)
    assert field.internal_vector().size() == 4


def _vec3_field(exec, mesh, name, factor):
    """A Vec3 field with another value in every component, and its (internal, boundary) arrays."""
    np = pytest.importorskip("numpy")
    field = neon.VectorVolumeField(exec, name, mesh)
    values = []
    for vector in (field.internal_vector(), field.boundary_data_value()):
        array = factor * (1.0 + np.arange(3.0 * vector.size()).reshape(-1, 3)) ** 1.5
        vector[:] = array
        values.append(array)
    return field, values


def _internal_and_boundary(field):
    np = pytest.importorskip("numpy")
    return [
        np.asarray(vector.copy_to_host())
        for vector in (field.internal_vector(), field.boundary_data_value())
    ]


def test_vec3_field_dot(executor):
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_3d_uniform_mesh(exec, 3, 2, 2)
    a, a_values = _vec3_field(exec, mesh, "a", 1.0)
    b, b_values = _vec3_field(exec, mesh, "b", -0.3)
    # not parallel to a
    b += neon.Vec3(1.0, -2.0, 4.0)
    b_values = [values + [1.0, -2.0, 4.0] for values in b_values]

    result = neon.dot(a, b)

    assert isinstance(result, neon.ScalarVolumeField)
    for actual, x, y in zip(_internal_and_boundary(result), a_values, b_values):
        np.testing.assert_allclose(actual, np.sum(x * y, axis=1), rtol=1e-12)


def test_vec3_field_dot_rejects_another_mesh(executor):
    name, exec = executor
    a = neon.VectorVolumeField(exec, "a", neon.create_2d_uniform_mesh(exec, 2, 2))
    b = neon.VectorVolumeField(exec, "b", neon.create_2d_uniform_mesh(exec, 2, 2))
    with pytest.raises(ValueError, match="same mesh"):
        neon.dot(a, b)


@pytest.mark.parametrize(
    "bc_type, value_key, fixed_sign",
    [("inletOutlet", "inletValue", -1.0), ("outletInlet", "outletValue", 1.0)],
)
def test_correct_boundary_conditions_with_a_flux(executor, bc_type, value_key, fixed_sign):
    """The sign of phi selects the fixed value or zero gradient on each patch."""
    np = pytest.importorskip("numpy")
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    phi = neon.ScalarSurfaceField(exec, "flux", mesh)
    d = neon.Dictionary()
    d.insert_string("type", bc_type)
    d.insert_double(value_key, 5.0)
    bcs = [neon.ScalarVolumeBoundary(mesh, d, patch) for patch in range(2)]
    alpha = neon.ScalarVolumeField(exec, "alpha", mesh, bcs)
    neon.fill(alpha.internal_vector(), 2.0)
    d.insert_vec3(value_key, neon.Vec3(5.0, 5.0, 5.0))
    bcs = [neon.VectorVolumeBoundary(mesh, d, patch) for patch in range(2)]
    U = neon.VectorVolumeField(exec, "U", mesh, bcs)
    neon.fill(U.internal_vector(), neon.Vec3(2.0, 2.0, 2.0))

    for sign, expected in [(fixed_sign, 5.0), (-fixed_sign, 2.0)]:
        neon.fill(phi.boundary_data_value(), sign)
        for field in (alpha, U):
            field.correct_boundary_conditions(phi)
            boundary = np.asarray(field.boundary_data_value().copy_to_host())
            np.testing.assert_array_equal(boundary, expected)


def test_correct_boundary_conditions_rejects_a_flux_of_another_mesh(executor):
    name, exec = executor
    field = neon.ScalarVolumeField(exec, "T", neon.create_1d_uniform_mesh(exec, 4))
    phi = neon.ScalarSurfaceField(exec, "phi", neon.create_1d_uniform_mesh(exec, 4))

    with pytest.raises(ValueError, match="same mesh"):
        field.correct_boundary_conditions(phi)
