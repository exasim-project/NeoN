// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>
#include <variant>

#include "NeoN/core/atomics.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/view.hpp"

namespace NeoN
{

/** @class AtomicRef
 * @brief Write-only reference to one element of an AtomicView.
 *
 * It has no read access, because reading an element while other threads update it is a race.
 */
template<typename ValueType>
class AtomicRef
{
public:

    KOKKOS_INLINE_FUNCTION
    AtomicRef(ValueType& target, bool isAtomic) : target_(&target), isAtomic_(isAtomic) {}

    KOKKOS_INLINE_FUNCTION
    void operator+=(const ValueType& value) const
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

    KOKKOS_INLINE_FUNCTION
    void operator-=(const ValueType& value) const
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

private:

    ValueType* target_;

    bool isAtomic_;
};

/** @class AtomicView
 * @brief View for kernels in which several iterations add to the same element.
 *
 * `sum[i] += value` is atomic if the executor runs the kernel on several threads, and a plain
 * update otherwise. Create it with atomicView(exec, view).
 *
 * @ingroup core
 */
template<typename ValueType>
class AtomicView
{
public:

    AtomicView(View<ValueType> view, bool isAtomic) : view_(view), isAtomic_(isAtomic) {}

    KOKKOS_INLINE_FUNCTION
    AtomicRef<ValueType> operator[](localIdx index) const { return {view_[index], isAtomic_}; }

private:

    View<ValueType> view_;

    bool isAtomic_;
};

/** @brief Wrap a view for accumulation in a kernel that runs on exec.
 *
 * Updates are plain on the SerialExecutor and on a CPUExecutor with one thread.
 */
template<typename ValueType>
AtomicView<ValueType> atomicView(const Executor& exec, View<ValueType> view)
{
    const bool oneThread =
        std::holds_alternative<SerialExecutor>(exec)
        || (std::holds_alternative<CPUExecutor>(exec) && CPUExecutor::exec().concurrency() == 1);
    return {view, !oneThread};
}

} // namespace NeoN
