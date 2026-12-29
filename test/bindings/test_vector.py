# SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

try:
    import jax.numpy as jnp
    has_jax = True
except:
    has_jax = False

import numpy as np
import neon
import pytest


def test_scalar_vector(executor):
    name, exec = executor

    v1 = neon.ScalarVector(exec, 10)
    assert v1.size() == len(v1) == 10
    assert not v1.empty()

    v2 = neon.ScalarVector(exec, 5, 3.14)
    assert v2.size() == 5

    v3 = neon.ScalarVector(exec, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert v3.size() == 5

    v1.resize(20)
    assert v1.size() == 20

    v_empty = neon.ScalarVector(exec, 0)
    assert v_empty.empty()


def test_vector_vector(executor):
    name, exec = executor

    vv1 = neon.VectorVector(exec, 10)
    assert vv1.size() == 10

    vv2 = neon.VectorVector(exec, 5, neon.Vec3(1.0, 2.0, 3.0))
    assert vv2.size() == 5

    vv3 = neon.VectorVector(exec, [neon.Vec3(i, i+1, i+2) for i in range(3)])
    assert vv3.size() == 3


def test_label_vector(executor):
    name, exec = executor

    lv1 = neon.LabelVector(exec, 10)
    assert lv1.size() == 10

    lv2 = neon.LabelVector(exec, 5, 42)
    assert lv2.size() == 5

    lv3 = neon.LabelVector(exec, [0, 1, 2, 3, 4])
    assert lv3.size() == 5


def test_copy_to_host():
    exec = neon.SerialExecutor()

    v1 = neon.ScalarVector(exec, [1.0, 2.0, 3.0])
    v2 = v1.copy_to_host()
    assert v1.size() == v2.size()

    vv1 = neon.VectorVector(exec, 5)
    vv2 = vv1.copy_to_host()
    assert vv1.size() == vv2.size()


def test_jax_operations(executor):
    """Test JAX operations on NeoN ScalarVectors.

    For CPU executors (Serial/CPU): convert directly via __array__.
    For GPU executors: copy to host first, then convert.
    """
    if not has_jax:
        return
    name, exec = executor

    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    v = neon.ScalarVector(exec, values)

    # GPU vectors must be copied to host before converting to JAX
    host_v = v.copy_to_host() if name == "gpu" else v

    arr = jnp.asarray(host_v)
    assert arr.shape == (5,)
    assert float(jnp.sum(arr)) == 15.0
    assert float(jnp.mean(arr)) == 3.0
    assert float(jnp.max(arr)) == 5.0
    assert float(jnp.min(arr)) == 1.0


def test_tensor_vector(executor):
    name, exec = executor

    tv1 = neon.TensorVector(exec, 10)
    assert tv1.size() == len(tv1) == 10

    tv2 = neon.TensorVector(exec, 5, neon.Tensor(2.0))
    assert tv2.size() == 5

    tv3 = neon.TensorVector(
        exec, [neon.Tensor(*[9 * i + k for k in range(9)]) for i in range(3)]
    )
    assert tv3.size() == 3


def test_tensor_vector_numpy_layout():
    """A Vector<Tensor> maps to an (n, 9) row major numpy view."""
    exec = neon.SerialExecutor()

    tensors = [neon.Tensor(*[9 * i + k for k in range(9)]) for i in range(4)]
    tv = neon.TensorVector(exec, tensors)

    arr = np.asarray(tv)
    assert arr.shape == (4, 9)
    assert arr.flags["C_CONTIGUOUS"]
    for i in range(4):
        assert list(arr[i]) == [float(9 * i + k) for k in range(9)]

    # uniform value construction fills every entry with the same tensor
    uniform = np.asarray(neon.TensorVector(exec, 3, neon.Tensor(1.0)))
    assert uniform.shape == (3, 9)
    for i in range(3):
        assert list(uniform[i]) == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def test_tensor_vector_copy_to_host(executor):
    name, exec = executor

    tensors = [neon.Tensor(*[9 * i + k for k in range(9)]) for i in range(3)]
    tv = neon.TensorVector(exec, tensors)

    host = tv.copy_to_host()
    assert host.size() == tv.size() == 3

    arr = np.asarray(host)
    assert arr.shape == (3, 9)
    for i in range(3):
        assert list(arr[i]) == [float(9 * i + k) for k in range(9)]


# vector class, values as np.asarray(vector) returns them, one value for every element
ASSIGNABLE = [
    pytest.param(neon.ScalarVector, np.array([1.5, -2.0, 3.25]), 4.5, id="scalar"),
    pytest.param(
        neon.VectorVector, np.arange(9.0).reshape(3, 3), neon.Vec3(1.0, 2.0, 3.0), id="Vec3"
    ),
    pytest.param(
        neon.TensorVector,
        np.arange(27.0).reshape(3, 9),
        neon.Tensor(*range(1, 10)),
        id="Tensor",
    ),
    pytest.param(neon.LabelVector, np.array([7, -1, 3]), 5, id="label"),
]


def _host(vector):
    return np.asarray(vector.copy_to_host())


@pytest.mark.parametrize(("cls", "values", "value"), ASSIGNABLE)
def test_full_slice_takes_a_numpy_array(executor, cls, values, value):
    v = cls(executor[1], 3)
    v[:] = values
    np.testing.assert_array_equal(_host(v), values)


@pytest.mark.parametrize(("cls", "values", "value"), ASSIGNABLE)
def test_full_slice_takes_one_value(executor, cls, values, value):
    v = cls(executor[1], 3)
    v[:] = value
    np.testing.assert_array_equal(_host(v), _host(cls(executor[1], 3, value)))


@pytest.mark.parametrize(("cls", "values", "value"), ASSIGNABLE)
def test_full_slice_copies_another_vector(executor, cls, values, value):
    v, other = cls(executor[1], 3), cls(executor[1], 3)
    other[:] = values
    v[:] = other
    other[:] = value
    np.testing.assert_array_equal(_host(v), values)


def test_full_slice_copies_a_vector_of_another_executor(executor):
    host = neon.ScalarVector(neon.SerialExecutor(), 3)
    host[:] = np.array([1.0, 2.0, 3.0])
    v = neon.ScalarVector(executor[1], 3)
    v[:] = host
    np.testing.assert_array_equal(_host(v), [1.0, 2.0, 3.0])
    back = neon.ScalarVector(neon.SerialExecutor(), 3)
    back[:] = v
    np.testing.assert_array_equal(_host(back), [1.0, 2.0, 3.0])


def test_full_slice_takes_a_strided_array(executor):
    v = neon.ScalarVector(executor[1], 3)
    v[:] = np.arange(6.0)[::2]
    np.testing.assert_array_equal(_host(v), [0.0, 2.0, 4.0])


def test_a_numpy_view_sees_the_assigned_values():
    v = neon.ScalarVector(neon.SerialExecutor(), 3)
    view = np.asarray(v)
    v[:] = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(view, [1.0, 2.0, 3.0])


def test_setting_the_internal_vector_of_a_field(executor):
    mesh = neon.create_1d_uniform_mesh(executor[1], 3)
    field = neon.ScalarVolumeField(executor[1], "T", mesh)
    field.internal_vector()[:] = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(_host(field.internal_vector()), [1.0, 2.0, 3.0])


def test_wrong_size_raises_and_leaves_the_vector_unchanged(executor):
    v = neon.ScalarVector(executor[1], 3, 1.0)
    with pytest.raises(ValueError, match="2 values but the vector has 3"):
        v[:] = np.zeros(2)
    with pytest.raises(ValueError, match="4 values but the vector has 3"):
        v[:] = neon.ScalarVector(executor[1], 4, 0.0)
    np.testing.assert_array_equal(_host(v), [1.0, 1.0, 1.0])


@pytest.mark.parametrize("key", [0, slice(0, 2)])
def test_only_the_full_slice_is_supported(executor, key):
    v = neon.ScalarVector(executor[1], 3)
    with pytest.raises(IndexError, match="full-slice"):
        v[key] = 1.0


def test_vector_vector_does_not_take_a_float():
    v = neon.VectorVector(neon.SerialExecutor(), 3)
    with pytest.raises(TypeError):
        v[:] = 0.0


def _other_executor(name):
    return neon.CPUExecutor() if name == "serial" else neon.SerialExecutor()


def _vector(cls, exec, values):
    v = cls(exec, len(values))
    v[:] = values
    return v


# every component of every element has another value, so a mixed-up index or component shows up
def _two_vectors(exec, cls, values):
    return _vector(cls, exec, values), _vector(cls, exec, 10 - 3 * values)


@pytest.mark.parametrize(("cls", "values", "value"), ASSIGNABLE)
def test_vector_add_and_sub(executor, cls, values, value):
    a, b = _two_vectors(executor[1], cls, values)
    np.testing.assert_allclose(_host(a + b), 10 - 2 * values, rtol=1e-12)
    np.testing.assert_allclose(_host(a - b), 4 * values - 10, rtol=1e-12)
    # the operands keep their values
    np.testing.assert_array_equal(_host(a), values)
    np.testing.assert_array_equal(_host(b), 10 - 3 * values)


@pytest.mark.parametrize(("cls", "values", "value"), ASSIGNABLE)
def test_vector_times_a_number(executor, cls, values, value):
    v = _vector(cls, executor[1], values)
    for result in (2 * v, v * 2):
        assert isinstance(result, cls)
        np.testing.assert_allclose(_host(result), 2 * values, rtol=1e-12)
    if cls is not neon.LabelVector:
        np.testing.assert_allclose(_host(0.1 * v), 0.1 * values, rtol=1e-12)


@pytest.mark.parametrize("cls", [neon.ScalarVector, neon.LabelVector])
def test_vector_times_vector(executor, cls):
    values = np.array([7, -1, 3])
    a, b = _two_vectors(executor[1], cls, values)
    np.testing.assert_allclose(_host(a * b), values * (10 - 3 * values), rtol=1e-12)


@pytest.mark.parametrize(("cls", "values", "value"), ASSIGNABLE)
def test_vector_in_place_operators_keep_the_object(executor, cls, values, value):
    a, b = _two_vectors(executor[1], cls, values)
    same = a
    a += b
    np.testing.assert_allclose(_host(a), 10 - 2 * values, rtol=1e-12)
    a -= b
    np.testing.assert_allclose(_host(a), values, rtol=1e-12)
    a *= 2
    np.testing.assert_allclose(_host(a), 2 * values, rtol=1e-12)
    if cls in (neon.ScalarVector, neon.LabelVector):
        a *= b
        np.testing.assert_allclose(_host(a), 2 * values * (10 - 3 * values), rtol=1e-12)
    assert a is same


def test_in_place_operator_changes_the_field(executor):
    mesh = neon.create_2d_uniform_mesh(executor[1], 2, 2)
    field = neon.VectorVolumeField(executor[1], "U", mesh)
    values = np.arange(12.0).reshape(4, 3)
    field.internal_vector()[:] = values
    v = field.internal_vector()
    v *= 0.5
    assert v is field.internal_vector()
    np.testing.assert_allclose(_host(field.internal_vector()), 0.5 * values, rtol=1e-12)


def _iadd(a, b):
    a += b


def _isub(a, b):
    a -= b


def _imul(a, b):
    a *= b


VECTOR_OPERATORS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "iadd": _iadd,
    "isub": _isub,
    "imul": _imul,
}


@pytest.mark.parametrize("op", VECTOR_OPERATORS.values(), ids=VECTOR_OPERATORS)
def test_vector_operators_reject_mismatched_operands(executor, op):
    name, exec = executor
    v = neon.ScalarVector(exec, 3, 2.0)
    with pytest.raises(ValueError, match="sizes differ, 3 and 2"):
        op(v, neon.ScalarVector(exec, 2, 1.0))
    with pytest.raises(ValueError, match="same executor"):
        op(v, neon.ScalarVector(_other_executor(name), 3, 1.0))
    np.testing.assert_array_equal(_host(v), [2.0, 2.0, 2.0])


def test_operations_without_a_clear_meaning_raise_type_error(executor):
    name, exec = executor
    s = neon.ScalarVector(exec, 3, 2.0)
    u = neon.VectorVector(exec, 3, neon.Vec3(1.0, 2.0, 3.0))
    t = neon.TensorVector(exec, 3, neon.Tensor(1.0))
    labels = neon.LabelVector(exec, 3, 2)
    for op in (
        lambda: u * u,
        lambda: t * t,
        lambda: s + u,
        lambda: s + 1.0,
        lambda: s / 2.0,
        lambda: -s,
        lambda: labels * 2.5,
        lambda: 2.5 * labels,
        lambda: _imul(labels, 2.5),
        lambda: _imul(u, u),
    ):
        with pytest.raises(TypeError):
            op()


def _components(value):
    """A number, Vec3 or Tensor as an array."""
    if isinstance(value, neon.Vec3):
        return np.array([value[i] for i in range(3)])
    if isinstance(value, neon.Tensor):
        return np.array([value[i, j] for i in range(3) for j in range(3)])
    return np.array(value)


# the largest and the smallest element are neither the first nor the last one
REDUCED = np.array([0.1, -7.5, 3.0, 42.25, 1.0 / 3.0, -2.0])


def test_scalar_vector_reductions(executor):
    v = _vector(neon.ScalarVector, executor[1], REDUCED)
    weights = _vector(neon.ScalarVector, executor[1], np.arange(1.0, 7.0))
    assert v.sum() == pytest.approx(REDUCED.sum(), rel=1e-12)
    assert v.sum(weights=weights) == pytest.approx((REDUCED * np.arange(1.0, 7.0)).sum(), rel=1e-12)
    assert v.max() == 42.25
    assert v.min() == -7.5


def test_reductions_of_values_with_one_sign(executor):
    """The start value of the reduction, e.g. 0, must not take part in max and min."""
    assert neon.ScalarVector(executor[1], [-3.0, -2.0]).max() == -2.0
    assert neon.ScalarVector(executor[1], [3.0, 2.0]).min() == 2.0
    assert neon.LabelVector(executor[1], [-3, -2]).max() == -2
    assert neon.LabelVector(executor[1], [3, 2]).min() == 2


def test_max_and_min_reach_infinity_and_skip_nan(executor):
    inf, nan = float("inf"), float("nan")
    assert neon.ScalarVector(executor[1], [-inf, -inf]).max() == -inf
    assert neon.ScalarVector(executor[1], [inf, inf]).min() == inf
    assert neon.ScalarVector(executor[1], [nan, 1.0, nan, -1.0]).max() == 1.0
    assert neon.ScalarVector(executor[1], [nan, 1.0, nan, -1.0]).min() == -1.0
    assert np.isnan(neon.ScalarVector(executor[1], [nan, nan]).max())
    assert np.isnan(neon.ScalarVector(executor[1], [nan, nan]).min())


def test_max_and_min_skip_nan_in_a_large_vector(executor):
    values = np.sin(np.arange(100_000.0))
    values[::7] = np.nan
    v = _vector(neon.ScalarVector, executor[1], values)
    assert v.max() == np.nanmax(values)
    assert v.min() == np.nanmin(values)


def test_reductions_of_a_large_vector(executor):
    values = np.sin(np.arange(100_000.0)) + 2.0
    v = _vector(neon.ScalarVector, executor[1], values)
    assert v.sum() == pytest.approx(values.sum(), rel=1e-12)
    assert v.max() == values.max()
    assert v.min() == values.min()


@pytest.mark.parametrize(("cls", "n"), [(neon.VectorVector, 3), (neon.TensorVector, 9)])
def test_sum_adds_component_by_component(executor, cls, n):
    values = (1.0 + np.arange(7.0 * n).reshape(7, n)) ** 1.3
    weights = np.arange(1.0, 8.0)
    v = _vector(cls, executor[1], values)
    w = _vector(neon.ScalarVector, executor[1], weights)
    np.testing.assert_allclose(_components(v.sum()), values.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(
        _components(v.sum(weights=w)), (values * weights[:, None]).sum(axis=0), rtol=1e-12
    )
    # no order of vectors
    assert not hasattr(v, "max")
    assert not hasattr(v, "min")


def test_label_vector_sum_does_not_overflow(executor):
    v = neon.LabelVector(executor[1], 3, 2**31 - 1)
    assert v.sum() == 3 * (2**31 - 1)
    assert v.max() == v.min() == 2**31 - 1


def test_volume_integral_on_a_3d_mesh(executor):
    mesh = neon.create_3d_uniform_mesh(executor[1], 3, 2, 4, Lx=3.0, Ly=4.0, Lz=2.0)
    # the integral of (x, y, z) over the box
    integral = _components(mesh.cell_centers.sum(weights=mesh.cell_volumes))
    np.testing.assert_allclose(integral, 24.0 * np.array([1.5, 2.0, 1.0]), rtol=1e-12)


def test_reductions_of_an_empty_vector(executor):
    exec = executor[1]
    v = neon.ScalarVector(exec, 0)
    assert v.sum() == 0.0
    assert v.sum(weights=neon.ScalarVector(exec, 0)) == 0.0
    assert neon.LabelVector(exec, 0).sum() == 0
    np.testing.assert_array_equal(_components(neon.VectorVector(exec, 0).sum()), np.zeros(3))
    with pytest.raises(ValueError, match="empty"):
        v.max()
    with pytest.raises(ValueError, match="empty"):
        v.min()


def test_sum_rejects_wrong_weights(executor):
    name, exec = executor
    v = neon.ScalarVector(exec, 3, 2.0)
    with pytest.raises(ValueError, match="sizes differ, 3 and 4"):
        v.sum(weights=neon.ScalarVector(exec, 4, 1.0))
    with pytest.raises(ValueError, match="same executor"):
        v.sum(weights=neon.ScalarVector(_other_executor(name), 3, 1.0))
