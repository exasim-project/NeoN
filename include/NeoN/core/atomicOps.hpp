// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>
#include <variant>

#include "NeoN/core/atomics.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/vec3.hpp"

namespace NeoN
{

/** @brief The larger of two values, per component for Vec3 and Tensor. */
template<typename T>
NEON_INLINE_FUNCTION T maxOf(const T& a, const T& b)
{
    return Kokkos::max(a, b);
}

/** @brief The smaller of two values, per component for Vec3 and Tensor. */
template<typename T>
NEON_INLINE_FUNCTION T minOf(const T& a, const T& b)
{
    return Kokkos::min(a, b);
}

NEON_INLINE_FUNCTION Vec3 maxOf(const Vec3& a, const Vec3& b)
{
    return Vec3(Kokkos::max(a[0], b[0]), Kokkos::max(a[1], b[1]), Kokkos::max(a[2], b[2]));
}

NEON_INLINE_FUNCTION Vec3 minOf(const Vec3& a, const Vec3& b)
{
    return Vec3(Kokkos::min(a[0], b[0]), Kokkos::min(a[1], b[1]), Kokkos::min(a[2], b[2]));
}

NEON_INLINE_FUNCTION Tensor maxOf(const Tensor& a, const Tensor& b)
{
    Tensor result;
    for (int k = 0; k < 9; ++k)
    {
        result.data()[k] = Kokkos::max(a.data()[k], b.data()[k]);
    }
    return result;
}

NEON_INLINE_FUNCTION Tensor minOf(const Tensor& a, const Tensor& b)
{
    Tensor result;
    for (int k = 0; k < 9; ++k)
    {
        result.data()[k] = Kokkos::min(a.data()[k], b.data()[k]);
    }
    return result;
}

/** @class AtomicRef
 * @brief Write-only reference returned by AtomicOps::operator().
 *
 * It has no read access, because reading an element while other threads update it is a race.
 */
template<typename T>
class AtomicRef
{
public:

    NEON_INLINE_FUNCTION
    AtomicRef(T& target, bool isAtomic) : target_(&target), isAtomic_(isAtomic) {}

    NEON_INLINE_FUNCTION
    void operator+=(const T& value) const
    {
        if (isAtomic_)
        {
            atomicAdd(target_, value);
        }
        else
        {
            *target_ += value;
        }
    }

    NEON_INLINE_FUNCTION
    void operator-=(const T& value) const
    {
        if (isAtomic_)
        {
            atomicSub(target_, value);
        }
        else
        {
            *target_ -= value;
        }
    }

    /** @brief Keep the larger of the element and value, per component for Vec3 and Tensor. */
    NEON_INLINE_FUNCTION
    void max(const T& value) const
    {
        if (isAtomic_)
        {
            atomicMax(target_, value);
        }
        else
        {
            *target_ = maxOf(*target_, value);
        }
    }

    /** @brief Keep the smaller of the element and value, per component for Vec3 and Tensor. */
    NEON_INLINE_FUNCTION
    void min(const T& value) const
    {
        if (isAtomic_)
        {
            atomicMin(target_, value);
        }
        else
        {
            *target_ = minOf(*target_, value);
        }
    }

private:

    T* target_;

    bool isAtomic_;
};

/** @class AtomicOps
 * @brief Marks the updates that several iterations of a kernel may make to the same element.
 *
 * `atomic(res[i]) += value` is atomic if the executor runs the kernel on several threads, and a
 * plain update otherwise. Create it with atomicOps(exec) before the kernel.
 *
 * @ingroup core
 */
class AtomicOps
{
public:

    explicit AtomicOps(bool isAtomic) : isAtomic_(isAtomic) {}

    template<typename T>
    NEON_INLINE_FUNCTION AtomicRef<T> operator()(T& target) const
    {
        return {target, isAtomic_};
    }

private:

    bool isAtomic_;
};

/** @brief The atomic marker for a kernel that runs on exec.
 *
 * Updates are plain on the SerialExecutor and on a CPUExecutor with one thread.
 */
inline AtomicOps atomicOps(const Executor& exec)
{
    const bool oneThread =
        std::holds_alternative<SerialExecutor>(exec)
        || (std::holds_alternative<CPUExecutor>(exec) && CPUExecutor::exec().concurrency() == 1);
    return AtomicOps(!oneThread);
}

} // namespace NeoN
