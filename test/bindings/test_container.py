# SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
#
# SPDX-License-Identifier: MIT

"""
Tests for NeoN container free functions Python bindings.

This module tests the fill and equal functions for various vector types.
"""

import neon
import numpy as np
import pytest


def _host(v):
    """The values of a vector as a NumPy array, also for a vector on the GPU."""
    return np.asarray(v.copy_to_host())


def _is_gpu(name):
    """np.asarray(v) is a view of the vector memory, which only host vectors have."""
    return name == "gpu"


def test_container_imports():
    """Test that all container-related functions can be accessed."""
    assert hasattr(neon, 'fill')
    assert hasattr(neon, 'fill_range')
    assert hasattr(neon, 'equal')


# ============================================================================
# fill tests for ScalarVector
# ============================================================================

def test_fill_scalar_vector(executor):
    """Test fill function with ScalarVector."""
    name, exec = executor
    v = neon.ScalarVector(exec, 10)

    # Fill with a value
    neon.fill(v, 3.14)

    # Verify all elements are filled
    assert neon.equal(v, 3.14)
    assert np.allclose(_host(v), 3.14)
    if _is_gpu(name):
        with pytest.raises(RuntimeError, match="only works for CPU vectors"):
            np.asarray(v)
        return

    # writing through the NumPy view changes the vector
    np_v = np.asarray(v)
    assert np_v.shape == (10,)
    np_v[0:4] = 42.0
    assert np.allclose(np_v[0:4], 42.0)
    assert np.allclose(np_v[4:], 3.14)
    np_v2 = np.asarray(v)
    assert np.allclose(np_v2[0:4], 42.0)
    assert not neon.equal(v, 3.14)


def test_fill_range_scalar_vector(executor):
    """Test fill_range function with ScalarVector."""
    name, exec = executor
    v = neon.ScalarVector(exec, 10, 0.0)  # Initialize with zeros

    # Fill a range with a value
    assert neon.equal(v, 0.0)  # All elements should be 0.0
    neon.fill_range(v, 5.0, 2, 7)
    assert not neon.equal(v, 0.0)

    np_v = _host(v)
    assert np.allclose(np_v[0:2], 0.0)  # The elements at indices 0-1 should be 0.0
    assert np.allclose(np_v[2:7], 5.0)


# ============================================================================
# fill tests for VectorVector (Vec3)
# ============================================================================

def test_fill_vector_vector(executor):
    """Test fill function with VectorVector (Vec3)."""
    name, exec = executor
    v = neon.VectorVector(exec, 10)

    # Fill with a Vec3 value
    fill_value = neon.Vec3(1.0, 2.0, 3.0)
    neon.fill(v, fill_value)
    assert neon.equal(v, fill_value)
    assert np.allclose(_host(v), [1.0, 2.0, 3.0])
    if _is_gpu(name):
        return

    # writing through the NumPy view changes the vector
    np_vec3 = np.asarray(v)
    assert np_vec3.shape == (10, 3)
    np_vec3[0:4, :] = np.array([42.0, 42.0, 42.0])
    assert np.allclose(np_vec3[0:4, :], [42.0, 42.0, 42.0])
    assert np.allclose(np_vec3[4:, :], [1.0, 2.0, 3.0])

    # Verify all elements changed filled
    assert not neon.equal(v, fill_value)


def test_fill_range_vector_vector(executor):
    """Test fill_range function with VectorVector."""
    name, exec = executor
    zero_vec = neon.Vec3(0.0, 0.0, 0.0)
    v = neon.VectorVector(exec, 10, zero_vec)

    assert neon.equal(v, zero_vec)
    # Fill a range with a value
    fill_value = neon.Vec3(1.0, 1.0, 1.0)
    neon.fill_range(v, fill_value, 3, 8)

    np_v = _host(v)
    assert np.allclose(
        np_v[0:3, :], [0.0, 0.0, 0.0]
    )  # The elements at indices 0-2 should be zero_vec
    assert np.allclose(
        np_v[3:8, :], [1.0, 1.0, 1.0]
    )  # The elements at indices 3-7 should be fill_value
    assert np.allclose(
        np_v[8:, :], [0.0, 0.0, 0.0]
    )  # The elements at indices 8-9 should be zero_vec


# ============================================================================
# fill tests for LabelVector
# ============================================================================

def test_fill_label_vector(executor):
    """Test fill function with LabelVector."""
    name, exec = executor
    v = neon.LabelVector(exec, 10)

    # Fill with a label value
    neon.fill(v, 42)

    # Verify all elements are filled
    assert neon.equal(v, 42)
    assert np.all(_host(v) == 42)
    if _is_gpu(name):
        return

    # writing through the NumPy view changes the vector
    np_v = np.asarray(v)
    assert np_v.shape == (10,)
    np_v[0:4] = 99
    assert np.allclose(np_v[0:4], 99)
    assert np.allclose(np_v[4:], 42)
    np_v2 = np.asarray(v)
    assert np.allclose(np_v2[0:4], 99)
    assert not neon.equal(v, 42)


def test_fill_range_label_vector(executor):
    """Test fill_range function with LabelVector."""
    name, exec = executor
    v = neon.LabelVector(exec, 10, 0)  # Initialize with zeros
    assert neon.equal(v, 0)

    # Fill a range with a value
    neon.fill_range(v, 99, 1, 5)

    np_v = _host(v)
    assert np.allclose(np_v[0:1], 0)  # The elements at index 0 should be 0
    assert np.allclose(np_v[1:5], 99)  # The elements at indices 1-4 should be 99
    assert np.allclose(np_v[5:], 0)  # The elements at indices 5-9 should be 0


# ============================================================================
# equal tests for ScalarVector
# ============================================================================

def test_equal_scalar_vector_value(executor):
    """Test equal function comparing ScalarVector to a value."""
    name, exec = executor

    # All same value
    v1 = neon.ScalarVector(exec, 5, 7.5)
    assert neon.equal(v1, 7.5)
    assert not neon.equal(v1, 0.0)


def test_equal_scalar_vectors(executor):
    """Test equal function comparing two ScalarVectors."""
    name, exec = executor

    v1 = neon.ScalarVector(exec, 5, 3.14)
    v2 = neon.ScalarVector(exec, 5, 3.14)
    v3 = neon.ScalarVector(exec, 5, 2.71)

    assert neon.equal(v1, v2)
    assert not neon.equal(v1, v3)


def test_equal_scalar_vectors_different_sizes(executor):
    """Test equal function with different sized vectors."""
    name, exec = executor

    v1 = neon.ScalarVector(exec, 5, 1.0)
    v2 = neon.ScalarVector(exec, 10, 1.0)

    # Different sizes should not be equal
    assert not neon.equal(v1, v2)


# ============================================================================
# equal tests for VectorVector
# ============================================================================

def test_equal_vector_vector_value(executor):
    """Test equal function comparing VectorVector to a Vec3 value."""
    name, exec = executor

    fill_val = neon.Vec3(1.0, 2.0, 3.0)
    v = neon.VectorVector(exec, 5, fill_val)

    assert neon.equal(v, fill_val)
    assert not neon.equal(v, neon.Vec3(0.0, 0.0, 0.0))


def test_equal_vector_vectors(executor):
    """Test equal function comparing two VectorVectors."""
    name, exec = executor

    val1 = neon.Vec3(1.0, 2.0, 3.0)
    val2 = neon.Vec3(4.0, 5.0, 6.0)

    v1 = neon.VectorVector(exec, 5, val1)
    v2 = neon.VectorVector(exec, 5, val1)
    v3 = neon.VectorVector(exec, 5, val2)

    assert neon.equal(v1, v2)
    assert not neon.equal(v1, v3)


# ============================================================================
# equal tests for LabelVector
# ============================================================================

def test_equal_label_vector_value(executor):
    """Test equal function comparing LabelVector to a value."""
    name, exec = executor

    v = neon.LabelVector(exec, 5, 123)

    assert neon.equal(v, 123)
    assert not neon.equal(v, 0)


def test_equal_label_vectors(executor):
    """Test equal function comparing two LabelVectors."""
    name, exec = executor

    v1 = neon.LabelVector(exec, 5, 42)
    v2 = neon.LabelVector(exec, 5, 42)
    v3 = neon.LabelVector(exec, 5, 99)

    assert neon.equal(v1, v2)
    assert not neon.equal(v1, v3)


# ============================================================================
# Edge cases
# ============================================================================

def test_fill_empty_vector(executor):
    """Test fill with an empty vector."""
    name, exec = executor
    v = neon.ScalarVector(exec, 0)

    # Should not crash
    neon.fill(v, 1.0)

    assert v.empty()
    assert v.size() == 0


def test_equal_empty_vectors(executor):
    """Test equal with empty vectors."""
    name, exec = executor

    v1 = neon.ScalarVector(exec, 0)
    v2 = neon.ScalarVector(exec, 0)

    # Empty vectors should be equal
    assert neon.equal(v1, v2)
