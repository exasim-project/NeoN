# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""In-place operators and ``field[:] = value`` on volume and surface fields.

Every field type shares one implementation (fieldOperators.hpp), so each test runs over
all four. Vec3 fields use values along the direction (1, 2, 3): the expected Vec3 result
is then the scalar expectation times that direction. Internal and boundary values start
different so a kernel that skips the boundary is caught.
"""

import gc

import pytest

import neon

np = pytest.importorskip("numpy")

FIELD_TYPES = {
    "scalar_volume": (neon.ScalarVolumeField, neon.ScalarVolumeField),
    "vec3_volume": (neon.VectorVolumeField, neon.ScalarVolumeField),
    "scalar_surface": (neon.ScalarSurfaceField, neon.ScalarSurfaceField),
    "vec3_surface": (neon.VectorSurfaceField, neon.ScalarSurfaceField),
}
DIRECTION = (1.0, 2.0, 3.0)


def _is_vec3(cls):
    return cls in (neon.VectorVolumeField, neon.VectorSurfaceField)


def _value(cls, x):
    """A value of the field's element type: x for scalars, x * (1, 2, 3) for Vec3."""
    if _is_vec3(cls):
        return neon.Vec3(*(x * c for c in DIRECTION))
    return x


def _field(cls, exec, mesh, internal, boundary):
    field = cls(exec, "f", mesh)
    neon.fill(field.internal_vector(), _value(cls, internal))
    neon.fill(field.boundary_data_value(), _value(cls, boundary))
    return field


def _assert_values(field, internal, boundary):
    scale = np.asarray(DIRECTION) if _is_vec3(type(field)) else 1.0
    internal_values = np.asarray(field.internal_vector().copy_to_host())
    boundary_values = np.asarray(field.boundary_data_value().copy_to_host())
    np.testing.assert_allclose(internal_values, np.broadcast_to(internal * scale, internal_values.shape))
    np.testing.assert_allclose(boundary_values, np.broadcast_to(boundary * scale, boundary_values.shape))


def _iadd_field(f, other, coeff):
    f += other
    return f


def _iadd_value(f, other, coeff):
    f += _value(type(f), 2.0)
    return f


def _isub_field(f, other, coeff):
    f -= other
    return f


def _isub_value(f, other, coeff):
    f -= _value(type(f), 2.0)
    return f


def _imul_scalar(f, other, coeff):
    f *= 2.0
    return f


def _imul_scalar_field(f, other, coeff):
    f *= coeff
    return f


def _idiv_scalar(f, other, coeff):
    f /= 2.0
    return f


def _idiv_scalar_field(f, other, coeff):
    f /= coeff
    return f


# f starts at 6 internal / 60 boundary; `other` and `coeff` at 2 internal / 20 boundary.
IN_PLACE_CASES = {
    "iadd_field": (_iadd_field, 8.0, 80.0),
    "iadd_value": (_iadd_value, 8.0, 62.0),
    "isub_field": (_isub_field, 4.0, 40.0),
    "isub_value": (_isub_value, 4.0, 58.0),
    "imul_scalar": (_imul_scalar, 12.0, 120.0),
    "imul_scalar_field": (_imul_scalar_field, 12.0, 1200.0),
    "idiv_scalar": (_idiv_scalar, 3.0, 30.0),
    "idiv_scalar_field": (_idiv_scalar_field, 3.0, 3.0),
}


@pytest.mark.parametrize("op, internal, boundary", IN_PLACE_CASES.values(), ids=IN_PLACE_CASES)
@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_in_place_operator_updates_internal_and_boundary(executor, cls, scalar_cls, op, internal, boundary):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    f = _field(cls, exec, mesh, 6.0, 60.0)
    other = _field(cls, exec, mesh, 2.0, 20.0)
    coeff = _field(scalar_cls, exec, mesh, 2.0, 20.0)
    identity = id(f)

    result = op(f, other, coeff)

    assert id(result) == identity
    _assert_values(f, internal, boundary)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_full_slice_assignment_copies_a_field(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    f = _field(cls, exec, mesh, 6.0, 60.0)
    other = _field(cls, exec, mesh, 2.0, 20.0)

    f[:] = other

    _assert_values(f, 2.0, 20.0)
    _assert_values(other, 2.0, 20.0)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_full_slice_assignment_fills_a_value(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    f = _field(cls, exec, mesh, 6.0, 60.0)

    f[:] = _value(cls, 5.0)

    _assert_values(f, 5.0, 5.0)


@pytest.mark.parametrize("cls", [neon.VectorVolumeField, neon.VectorSurfaceField], ids=["volume", "surface"])
def test_full_slice_assignment_of_a_float_fills_every_vec3_component(executor, cls):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    f = _field(cls, exec, mesh, 6.0, 60.0)

    f[:] = 0.0
    _assert_values(f, 0.0, 0.0)

    f[:] = 2.5
    values = np.asarray(f.internal_vector().copy_to_host())
    np.testing.assert_allclose(values, np.full(values.shape, 2.5))


@pytest.mark.parametrize("key", [slice(0, 2), slice(1, None), slice(None, None, 2), 0])
@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_partial_assignment_raises_index_error(executor, cls, scalar_cls, key):
    """Only ``[:]`` is supported: a partial update would leave the boundary inconsistent."""
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    f = _field(cls, exec, mesh, 6.0, 60.0)

    with pytest.raises(IndexError):
        f[key] = _value(cls, 5.0)
    with pytest.raises(IndexError):
        f[key] = _field(cls, exec, mesh, 2.0, 20.0)
    _assert_values(f, 6.0, 60.0)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_in_place_operators_reject_mismatched_meshes(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    other_mesh = neon.create_1d_uniform_mesh(exec, 8)
    f = _field(cls, exec, mesh, 6.0, 60.0)
    other = _field(cls, exec, other_mesh, 2.0, 20.0)
    coeff = _field(scalar_cls, exec, other_mesh, 2.0, 20.0)

    for op in (_iadd_field, _isub_field, _imul_scalar_field, _idiv_scalar_field):
        with pytest.raises(ValueError):
            op(f, other, coeff)
    with pytest.raises(ValueError):
        f[:] = other
    _assert_values(f, 6.0, 60.0)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_constructor_with_a_start_value(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)

    f = cls(exec, "nut", mesh, _value(cls, 5.0))

    assert f.name == "nut"
    _assert_values(f, 5.0, 5.0)
    # the boundary conditions are calculated: they keep the values
    f.correct_boundary_conditions()
    _assert_values(f, 5.0, 5.0)
    _assert_values(cls(exec, "nut", mesh, value=_value(cls, 0.0)), 0.0, 0.0)


BOUNDARY_CONDITIONS = {
    neon.ScalarVolumeField: neon.create_calculated_volume_bcs_scalar,
    neon.VectorVolumeField: neon.create_calculated_volume_bcs_vec3,
    neon.ScalarSurfaceField: neon.create_calculated_surface_bcs_scalar,
    neon.VectorSurfaceField: neon.create_calculated_surface_bcs_vec3,
}


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_constructor_tells_a_value_from_boundary_conditions(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)

    _assert_values(cls(exec, "f", mesh, BOUNDARY_CONDITIONS[cls](mesh)), 0.0, 0.0)
    for wrong in ("1.0", [1.0], None):
        with pytest.raises(TypeError):
            cls(exec, "f", mesh, wrong)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_constructor_with_a_start_value_keeps_the_mesh_alive(executor, cls, scalar_cls):
    name, exec = executor
    f = cls(exec, "f", neon.create_2d_uniform_mesh(exec, 3, 2), _value(cls, 1.0))
    gc.collect()
    assert f.mesh().n_cells() == 6


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_repr_names_the_field_its_size_and_executor(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    f = cls(exec, "p", mesh)

    size = "7 internal faces" if "Surface" in cls.__name__ else "6 cells"
    assert repr(f) == f'{cls.__name__}("p", {size}, {exec.name()})'
    assert str(f) == repr(f)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_unary_minus(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    f = _field(cls, exec, mesh, 6.0, 60.0)

    result = -f

    assert isinstance(result, cls)
    _assert_values(result, -6.0, -60.0)
    _assert_values(f, 6.0, 60.0)


VEC3_FIELDS = [neon.VectorVolumeField, neon.VectorSurfaceField]


@pytest.mark.parametrize("cls", VEC3_FIELDS)
def test_vec3_field_sum_and_scaling(executor, cls):
    name, exec = executor
    mesh = neon.create_3d_uniform_mesh(exec, 2, 3, 2)
    u = _field(cls, exec, mesh, 6.0, 60.0)
    v = _field(cls, exec, mesh, 2.0, 20.0)

    for result, internal, boundary in (
        (u + v, 8.0, 80.0),
        (2.0 * u, 12.0, 120.0),
        (u * 2.0, 12.0, 120.0),
        (2 * u, 12.0, 120.0),
        (u / 4.0, 1.5, 15.0),
    ):
        assert isinstance(result, cls)
        _assert_values(result, internal, boundary)
    # the operands keep their values
    _assert_values(u, 6.0, 60.0)
    _assert_values(v, 2.0, 20.0)


@pytest.mark.parametrize("cls", VEC3_FIELDS)
def test_vec3_field_sum_rejects_another_mesh(executor, cls):
    name, exec = executor
    u = cls(exec, "u", neon.create_2d_uniform_mesh(exec, 2, 2))
    v = cls(exec, "v", neon.create_2d_uniform_mesh(exec, 2, 2))
    with pytest.raises(ValueError, match="same mesh"):
        u + v


@pytest.mark.parametrize("cls", VEC3_FIELDS)
def test_vec3_field_results_keep_the_mesh_alive(executor, cls):
    name, exec = executor

    def results():
        mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
        u = _field(cls, exec, mesh, 6.0, 60.0)
        return [-u, 2.0 * u, u * 2.0, u / 2.0]

    fields = results()
    gc.collect()
    for f in fields:
        assert f.mesh().n_cells() == 6


@pytest.mark.parametrize("cls", VEC3_FIELDS)
def test_vec3_field_results_are_new_fields(executor, cls):
    """Not copies of the operand: a copy would also take its name and database key."""
    name, exec = executor
    u = _field(cls, exec, neon.create_2d_uniform_mesh(exec, 3, 2), 6.0, 60.0)
    for r in [-u, 2.0 * u, u * 2.0, u / 2.0]:
        assert r.name == "tmp"


def test_negated_scalar_surface_field_is_a_new_field(executor):
    name, exec = executor
    f = neon.ScalarSurfaceField(exec, "f", neon.create_2d_uniform_mesh(exec, 3, 2), 2.0)
    r = -f
    assert r.name == "tmp"
    np.testing.assert_array_equal(np.asarray(r.internal_vector().copy_to_host()), -2.0)


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_copy_is_independent(executor, cls, scalar_cls):
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    f = _field(cls, exec, mesh, 6.0, 60.0)

    c = neon.copy(f)

    assert type(c) is cls
    assert c.name == f.name
    _assert_values(c, 6.0, 60.0)
    c[:] = _value(cls, 1.0)
    c.name = "c"
    _assert_values(f, 6.0, 60.0)
    assert f.name == "f"
    f[:] = _value(cls, 2.0)
    _assert_values(c, 1.0, 1.0)


BOUNDARY_TYPES = {
    neon.ScalarVolumeField: neon.ScalarVolumeBoundary,
    neon.VectorVolumeField: neon.VectorVolumeBoundary,
    neon.ScalarSurfaceField: neon.ScalarSurfaceBoundary,
    neon.VectorSurfaceField: neon.VectorSurfaceBoundary,
}


@pytest.mark.parametrize("cls, scalar_cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_copy_has_the_boundary_conditions(executor, cls, scalar_cls):
    name, exec = executor

    def copied_field():
        mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
        d = neon.Dictionary({"type": "fixedValue", "fixedValue": _value(cls, 7.0)})
        f = cls(exec, "f", mesh, [BOUNDARY_TYPES[cls](mesh, d, patch) for patch in range(4)])
        return neon.copy(f)

    c = copied_field()
    gc.collect()
    c[:] = _value(cls, 1.0)
    c.correct_boundary_conditions()
    _assert_values(c, 1.0, 7.0)
    assert c.mesh().n_cells() == 6


def test_copy_has_the_values_set_on_a_patch(executor):
    """set_patch_fixed_values sets boundary data that only the assembly of an operator reads."""
    name, exec = executor
    mesh = neon.create_2d_uniform_mesh(exec, 3, 2)
    gamma = neon.ScalarSurfaceField(exec, "gamma", mesh, 1.0)
    T = neon.ScalarVolumeField(exec, "T", mesh, 1.0)
    T.set_patch_fixed_values(1, np.array([3.0, 4.0]))

    def assemble(field):
        eqn = neon.imp.laplacian(gamma, field) + neon.imp.laplacian(gamma, field)
        scheme = neon.TokenList(["Gauss", "linear", "uncorrected"])
        eqn.read(neon.Dictionary({"laplacianSchemes": {"laplacian(gamma,T)": scheme}}))
        return neon.assemble_spatial(eqn, mesh)

    values, rhs = assemble(neon.copy(T))

    expected_values, expected_rhs = assemble(T)
    assert np.abs(expected_rhs).max() > 0.0
    np.testing.assert_allclose(rhs, expected_rhs, rtol=1e-12)
    np.testing.assert_allclose(values, expected_values, rtol=1e-12)


def test_copy_belongs_to_no_database(executor):
    name, exec = executor
    T = neon.ScalarVolumeField(exec, "T", neon.create_1d_uniform_mesh(exec, 4), 1.0)
    c = neon.copy(T)
    assert not c.has_database()
    with pytest.raises(RuntimeError, match="unregistered field"):
        neon.old_time(c)
