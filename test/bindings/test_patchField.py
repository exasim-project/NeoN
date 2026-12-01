# SPDX-FileCopyrightText: 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""``field.boundary_field[patch]``: per-patch values on the device, by patch name or index.

Each test runs on the scalar and Vec3 volume and surface fields. The 1-D mesh has two
one-face patches, named here as a mesh reader would name them; the patch-size mismatch
test rebuilds it with both boundary faces in one patch. Vec3 values use the direction
(1, 2, 3) so one scalar expectation covers both value types.
"""

import pytest

import neon

np = pytest.importorskip("numpy")

FIELD_TYPES = {
    "scalar_volume": neon.ScalarVolumeField,
    "vec3_volume": neon.VectorVolumeField,
    "scalar_surface": neon.ScalarSurfaceField,
    "vec3_surface": neon.VectorSurfaceField,
}
SCALAR_FIELD = {
    neon.ScalarVolumeField: neon.ScalarVolumeField,
    neon.VectorVolumeField: neon.ScalarVolumeField,
    neon.ScalarSurfaceField: neon.ScalarSurfaceField,
    neon.VectorSurfaceField: neon.ScalarSurfaceField,
}
DIRECTION = (1.0, 2.0, 3.0)


def _is_vec3(cls):
    return cls in (neon.VectorVolumeField, neon.VectorSurfaceField)


def _value(cls, x):
    if _is_vec3(cls):
        return neon.Vec3(*(x * c for c in DIRECTION))
    return x


def _expected(cls, values):
    values = np.asarray(values, dtype=float)
    if _is_vec3(cls):
        return np.outer(values, DIRECTION)
    return values


def _mesh(exec):
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    mesh.boundary_mesh().set_patch_names(["left", "right"])
    return mesh


def _single_patch_mesh(exec):
    """The 1-D mesh with both boundary faces in one two-face patch."""
    mesh = neon.create_1d_uniform_mesh(exec, 4)
    b = mesh.boundary_mesh()
    boundary = neon.BoundaryMesh(
        exec,
        b.face_owners(),
        b.face_centers(),
        b.owner_cell_centers(),
        b.face_normals(),
        b.face_areas(),
        b.face_unit_normals(),
        b.delta(),
        b.weights(),
        b.delta_coeffs(),
        [0, 2],
        0,
        [],
    )
    return neon.UnstructuredMesh(
        mesh.points,
        mesh.cell_volumes,
        mesh.cell_centers,
        mesh.face_normals,
        mesh.face_centers,
        mesh.face_areas,
        mesh.face_owners,
        mesh.face_neighbors,
        boundary,
    )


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


# A view writes straight into its field: no ``boundary_field[patch] = ...`` afterwards.
VIEW_WRITES = {
    "iadd_value": (lambda pf, cls: pf.__iadd__(_value(cls, 1.5)), 2.5),
    "imul_scalar": (lambda pf, cls: pf.__imul__(4.0), 4.0),
    "set_value": (lambda pf, cls: pf.__setitem__(slice(None), _value(cls, 5.0)), 5.0),
    "set_numpy": (lambda pf, cls: pf.__setitem__(slice(None), _expected(cls, [6.0])), 6.0),
}


@pytest.mark.parametrize("write, expected", VIEW_WRITES.values(), ids=VIEW_WRITES)
@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_view_writes_reach_the_field(executor, cls, write, expected):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)
    pf = f.boundary_field["left"]

    write(pf, cls)

    np.testing.assert_allclose(_boundary(f), _expected(cls, [expected, 2.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_view_reads_the_current_field_values(executor, cls):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)
    pf = f.boundary_field["left"]

    f.boundary_field["left"] = _value(cls, 9.0)

    np.testing.assert_allclose(np.asarray(pf), _expected(cls, [9.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_view_keeps_its_field_alive(executor, cls):
    name, exec = executor
    pf = _field(cls, exec, _mesh(exec), 1.0, 2.0).boundary_field["left"]

    pf += _value(cls, 1.0)

    np.testing.assert_allclose(np.asarray(pf), _expected(cls, [2.0]))


@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_field_in_place_keeps_identity(executor, cls):
    name, exec = executor
    pf = _field(cls, exec, _mesh(exec), 1.0, 2.0).boundary_field["left"]
    identity = id(pf)

    pf *= 4.0

    assert id(pf) == identity
    np.testing.assert_allclose(np.asarray(pf), _expected(cls, [4.0]))


@pytest.mark.parametrize("key", [slice(0, 1), slice(None, None, 2), 0])
@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_field_partial_assignment_raises_index_error(executor, cls, key):
    name, exec = executor
    f = _field(cls, exec, _mesh(exec), 1.0, 2.0)
    pf = f.boundary_field["left"]

    with pytest.raises(IndexError):
        pf[key] = _value(cls, 5.0)
    np.testing.assert_allclose(_boundary(f), _expected(cls, [1.0, 2.0]))


# a = 6, b = 2 on the patch; s is a scalar patch field of 3.
ARITHMETIC_CASES = {
    "add_value": (lambda a, b, s, v: a + v(1.0), 7.0),
    "radd_value": (lambda a, b, s, v: v(1.0) + a, 7.0),
    "add_patch": (lambda a, b, s, v: a + b, 8.0),
    "sub_patch": (lambda a, b, s, v: a - b, 4.0),
    "rsub_value": (lambda a, b, s, v: v(10.0) - a, 4.0),
    "neg": (lambda a, b, s, v: -a, -6.0),
    "mul_scalar": (lambda a, b, s, v: a * 2.0, 12.0),
    "rmul_scalar": (lambda a, b, s, v: 2.0 * a, 12.0),
    "mul_scalar_patch": (lambda a, b, s, v: a * s, 18.0),
    "div_scalar_patch": (lambda a, b, s, v: a / s, 2.0),
    "sub_product": (lambda a, b, s, v: a - b * s, 0.0),
    "value_times_scalar_patch": (lambda a, b, s, v: v(1.0) * s, 3.0),
    "scalar_patch_times_value": (lambda a, b, s, v: s * v(1.0), 3.0),
}


@pytest.mark.parametrize("op, expected", ARITHMETIC_CASES.values(), ids=ARITHMETIC_CASES)
@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_field_arithmetic(executor, cls, op, expected):
    name, exec = executor
    mesh = _mesh(exec)
    a = _field(cls, exec, mesh, 6.0, 0.0).boundary_field["left"]
    b = _field(cls, exec, mesh, 2.0, 0.0).boundary_field["left"]
    s = _field(SCALAR_FIELD[cls], exec, mesh, 3.0, 0.0).boundary_field["left"]

    result = op(a, b, s, lambda x: _value(cls, x))

    np.testing.assert_allclose(np.asarray(result), _expected(cls, [expected]))
    np.testing.assert_allclose(np.asarray(a), _expected(cls, [6.0]))


def test_scalar_patch_field_times_vec3_patch_is_a_vec3_patch(executor):
    name, exec = executor
    mesh = _mesh(exec)
    s = _field(neon.ScalarVolumeField, exec, mesh, 3.0, 0.0).boundary_field["left"]
    v = _field(neon.VectorVolumeField, exec, mesh, 1.0, 0.0).boundary_field["left"]

    result = s * v

    assert isinstance(result, neon.VectorPatchField)
    np.testing.assert_allclose(np.asarray(result), np.outer([3.0], DIRECTION))


def test_scalar_patch_field_rtruediv(executor):
    name, exec = executor
    pf = _field(neon.ScalarVolumeField, exec, _mesh(exec), 4.0, 0.0).boundary_field["left"]

    np.testing.assert_allclose(np.asarray(12.0 / pf), [3.0])


PATCH_SIZE_MISMATCH = {
    "add": lambda one, two: one + two,
    "sub": lambda one, two: one - two,
    "mul": lambda one, two: one * two,
    "div": lambda one, two: one / two,
    "iadd": lambda one, two: one.__iadd__(two),
}


@pytest.mark.parametrize("op", PATCH_SIZE_MISMATCH.values(), ids=PATCH_SIZE_MISMATCH)
def test_patch_field_arithmetic_with_mismatched_sizes_raises_value_error(executor, op):
    name, exec = executor
    one_face = neon.ScalarVolumeField(exec, "f", _mesh(exec)).boundary_field[0]
    two_faces = neon.ScalarVolumeField(exec, "f", _single_patch_mesh(exec)).boundary_field[0]
    assert (len(one_face), len(two_faces)) == (1, 2)

    with pytest.raises(ValueError, match="1 and 2 faces"):
        op(one_face, two_faces)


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


@pytest.mark.skipif(
    not (neon.__has_serial__ and neon.__has_cpu__), reason="needs two executors"
)
@pytest.mark.parametrize("cls", FIELD_TYPES.values(), ids=FIELD_TYPES)
def test_patch_assignment_across_executors_raises_value_error(cls):
    serial, cpu = neon.SerialExecutor(), neon.CPUExecutor()
    f = _field(cls, serial, _mesh(serial), 1.0, 2.0)
    other = _field(cls, cpu, _mesh(cpu), 3.0, 4.0)

    with pytest.raises(ValueError, match="executor"):
        f.boundary_field["left"] = other.boundary_field["right"]
    np.testing.assert_allclose(_boundary(f), _expected(cls, [1.0, 2.0]))
