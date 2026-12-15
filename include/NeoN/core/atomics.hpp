// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"

namespace NeoN
{

/** @brief Atomic accumulation into a value of a templated kernel.
 *
 * Kokkos::atomic_add on a Vec3 (24 bytes) has no lock-free form: on a GPU it takes a lock per
 * update, which makes a face loop that scatters Vec3 values to cells many times slower than the
 * same loop on scalars. The Vec3 and Tensor overloads update the components separately, each
 * lock-free; atomicMax and atomicMin also act per component. The sum per component is the same;
 * a reader that runs concurrently could see a partly updated vector, which no accumulation loop
 * does. */
template<typename T>
KOKKOS_INLINE_FUNCTION void atomicAdd(T* dest, const T& value)
{
    Kokkos::atomic_add(dest, value);
}

template<typename T>
KOKKOS_INLINE_FUNCTION void atomicSub(T* dest, const T& value)
{
    Kokkos::atomic_sub(dest, value);
}

template<typename T>
KOKKOS_INLINE_FUNCTION void atomicMax(T* dest, const T& value)
{
    Kokkos::atomic_max(dest, value);
}

template<typename T>
KOKKOS_INLINE_FUNCTION void atomicMin(T* dest, const T& value)
{
    Kokkos::atomic_min(dest, value);
}

KOKKOS_INLINE_FUNCTION void atomicAdd(Vec3* dest, const Vec3& value)
{
    Kokkos::atomic_add(&(*dest)[0], value[0]);
    Kokkos::atomic_add(&(*dest)[1], value[1]);
    Kokkos::atomic_add(&(*dest)[2], value[2]);
}

KOKKOS_INLINE_FUNCTION void atomicSub(Vec3* dest, const Vec3& value)
{
    Kokkos::atomic_sub(&(*dest)[0], value[0]);
    Kokkos::atomic_sub(&(*dest)[1], value[1]);
    Kokkos::atomic_sub(&(*dest)[2], value[2]);
}

KOKKOS_INLINE_FUNCTION void atomicMax(Vec3* dest, const Vec3& value)
{
    Kokkos::atomic_max(&(*dest)[0], value[0]);
    Kokkos::atomic_max(&(*dest)[1], value[1]);
    Kokkos::atomic_max(&(*dest)[2], value[2]);
}

KOKKOS_INLINE_FUNCTION void atomicMin(Vec3* dest, const Vec3& value)
{
    Kokkos::atomic_min(&(*dest)[0], value[0]);
    Kokkos::atomic_min(&(*dest)[1], value[1]);
    Kokkos::atomic_min(&(*dest)[2], value[2]);
}

KOKKOS_INLINE_FUNCTION void atomicAdd(Tensor* dest, const Tensor& value)
{
    for (int k = 0; k < 9; ++k)
    {
        Kokkos::atomic_add(&dest->data()[k], value.data()[k]);
    }
}

KOKKOS_INLINE_FUNCTION void atomicSub(Tensor* dest, const Tensor& value)
{
    for (int k = 0; k < 9; ++k)
    {
        Kokkos::atomic_sub(&dest->data()[k], value.data()[k]);
    }
}

KOKKOS_INLINE_FUNCTION void atomicMax(Tensor* dest, const Tensor& value)
{
    for (int k = 0; k < 9; ++k)
    {
        Kokkos::atomic_max(&dest->data()[k], value.data()[k]);
    }
}

KOKKOS_INLINE_FUNCTION void atomicMin(Tensor* dest, const Tensor& value)
{
    for (int k = 0; k < 9; ++k)
    {
        Kokkos::atomic_min(&dest->data()[k], value.data()[k]);
    }
}

} // namespace NeoN
