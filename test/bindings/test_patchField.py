# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""``field.boundary_field[patch]``: per-patch values on the device, by patch name or index.

The 1-D mesh has two one-face patches, named here as a mesh reader would name them. Vec3
values use the direction (1, 2, 3) so one scalar expectation covers both field types.
"""

import pytest

import neon

np = pytest.importorskip("numpy")

FIELD_TYPES = {
    "scalar": neon.ScalarVolumeField,
    "vec3": neon.VectorVolumeField,
}
DIRECTION = (1.0, 2.0, 3.0)


def _value(cls, x):
    if cls is neon.VectorVolumeField:
        return neon.Vec3(*(x * c for c in DIRECTION))
    return x


def _expected(cls, values):
    values = np.asarray(values, dtype=float)
    if cls is neon.VectorVolumeField:
        return np.outer(values, DIRECTION)
    return values


def _mesh(exec):
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    mesh.boundary_mesh().set_patch_names(["left", "right"])
    return mesh


def _field(cls, exec, mesh, left, right):
    field = cls(exec, "f", mesh)
    field.boundary_field["left"] = _value(cls, left)
    field.boundary_field["right"] = _value(cls, right)
    return field


def _boundary(field):
    return np.asarray(field.boundary_data_value().copy_to_host())


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_get_by_name_matches_index(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    by_name = np.asarray(f.boundary_field["right"])

    np.testing.assert_allclose(by_name, np.asarray(f.boundary_field[1]))
    np.testing.assert_allclose(by_name, _expected(cls, [2.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_set_value_writes_only_that_patch(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    f.boundary_field[0] = _value(cls, 5.0)

    np.testing.assert_allclose(_boundary(f), _expected(cls, [5.0, 2.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_set_numpy(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    f.boundary_field["right"] = _expected(cls, [7.0])

    np.testing.assert_allclose(_boundary(f), _expected(cls, [1.0, 7.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_set_patch_field(executor, cls):
    name, exec = executor
    mesh = _mesh(exec)
    f = _field(cls, exec, mesh, 1.0, 2.0)
    other = _field(cls, exec, mesh, 3.0, 4.0)

    f.boundary_field["left"] = other.boundary_field["right"]

    np.testing.assert_allclose(_boundary(f), _expected(cls, [4.0, 2.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_in_place_add(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    f.boundary_field["left"] += _value(cls, 1.5)

    np.testing.assert_allclose(_boundary(f), _expected(cls, [2.5, 2.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_field_in_place_keeps_identity(executor, cls):
    name, exec = executor
    pf = _field(cls, exec, _mesh(exec), 1.0, 2.0).boundary_field["left"]
    identity = id(pf)

    pf *= 4.0

    assert id(pf) == identity
    np.testing.assert_allclose(np.asarray(pf), _expected(cls, [4.0]))


# a = 6, b = 2 on the patch; s is a scalar patch field of 3.
ARITHMETIC_CASES = {
    "add_value": (lambda a, b, s, v: a + v(1.0), 7.0),
    "add_patch": (lambda a, b, s, v: a + b, 8.0),
    "sub_patch": (lambda a, b, s, v: a - b, 4.0),
    "neg": (lambda a, b, s, v: -a, -6.0),
    "mul_scalar": (lambda a, b, s, v: a * 2.0, 12.0),
    "rmul_scalar": (lambda a, b, s, v: 2.0 * a, 12.0),
    "mul_scalar_patch": (lambda a, b, s, v: a * s, 18.0),
    "div_scalar_patch": (lambda a, b, s, v: a / s, 2.0),
    "sub_product": (lambda a, b, s, v: a - b * s, 0.0),
}


@pytest.mark.parametrize("op, expected", ARITHMETIC_CASES.values(), ids=ARITHMETIC_CASES)
@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_field_arithmetic(executor, cls, op, expected):
    name, exec = executor
    mesh = _mesh(exec)
    a = _field(cls, exec, mesh, 6.0, 0.0).boundary_field["left"]
    b = _field(cls, exec, mesh, 2.0, 0.0).boundary_field["left"]
    s = _field(neon.ScalarVolumeField, exec, mesh, 3.0, 0.0).boundary_field["left"]

    result = op(a, b, s, lambda x: _value(cls, x))

    np.testing.assert_allclose(np.asarray(result), _expected(cls, [expected]))
    np.testing.assert_allclose(np.asarray(a), _expected(cls, [6.0]))


# Reflected value ops: scalar fields only, because ``Vec3.__add__`` / ``__sub__`` raise
# TypeError on an unknown operand instead of deferring to the patch field.
SCALAR_REFLECTED_CASES = {
    "radd_value": (lambda pf: 1.0 + pf, 5.0),
    "rsub_value": (lambda pf: 10.0 - pf, 6.0),
    "rtruediv_value": (lambda pf: 12.0 / pf, 3.0),
}


@pytest.mark.parametrize("op, expected", SCALAR_REFLECTED_CASES.values(), ids=SCALAR_REFLECTED_CASES)
def test_scalar_patch_field_reflected_arithmetic(executor, op, expected):
    name, exec = executor
    pf = _field(neon.ScalarVolumeField, exec, _mesh(exec), 4.0, 0.0).boundary_field["left"]

    np.testing.assert_allclose(np.asarray(op(pf)), [expected])


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_unknown_name_raises_key_error(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    with pytest.raises(KeyError, match="ceiling"):
        f.boundary_field["ceiling"]
    with pytest.raises(KeyError):
        f.boundary_field["ceiling"] = _value(cls, 1.0)


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_index_out_of_range_raises_index_error(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    with pytest.raises(IndexError):
        f.boundary_field[2]


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_boundary_field_wrong_size_raises_value_error(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)

    with pytest.raises(ValueError, match="2 values but patch 1 has 1 faces"):
        f.boundary_field["right"] = _expected(cls, [1.0, 2.0])
    np.testing.assert_allclose(_boundary(f), _expected(cls, [1.0, 2.0]))


def test_boundary_field_set_drives_the_laplacian_like_set_patch_fixed_values(executor):
    """Setting a patch forces it (valueFraction 1), the same as set_patch_fixed_values."""
    name, exec = executor
    mesh = _mesh(exec)
    gamma = neon.ScalarSurfaceField(exec, "gamma", mesh)
    neon.fill(gamma.internal_vector(), 1.0)
    neon.fill(gamma.boundary_data_value(), 1.0)
    schemes = neon.Dictionary()
    laplacian_schemes = neon.Dictionary()
    laplacian_schemes.insert_token_list(
        "laplacian(gamma,T)", neon.TokenList(["Gauss", "linear", "uncorrected"])
    )
    schemes.insert_dict("laplacianSchemes", laplacian_schemes)

    def assemble(T):
        eqn = neon.imp.laplacian(gamma, T) + neon.imp.laplacian(gamma, T)
        eqn.read(schemes)
        return [np.array(part) for part in neon.assemble_spatial(eqn, mesh)]

    by_setter = neon.ScalarVolumeField(exec, "T", mesh)
    by_setter.set_patch_fixed_values(1, np.array([5.0]))
    by_boundary_field = neon.ScalarVolumeField(exec, "T", mesh)

    by_boundary_field.boundary_field["right"] = 5.0

    for expected, actual in zip(assemble(by_setter), assemble(by_boundary_field)):
        np.testing.assert_allclose(actual, expected)
