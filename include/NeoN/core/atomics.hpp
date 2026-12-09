// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

namespace NeoN
{

/** @brief Atomic accumulation into a value of a templated kernel.
 *
 * Kokkos::atomic_add on a Vec3 (24 bytes) has no lock-free form: on a GPU it takes a lock per
 * update, which makes a face loop that scatters Vec3 values to cells many times slower than the
 * same loop on scalars. The Vec3 overloads update the three components separately, each
 * lock-free. The sum per component is the same; a reader that runs concurrently could see a
 * partly updated vector, which no accumulation loop does. */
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

} // namespace NeoN
