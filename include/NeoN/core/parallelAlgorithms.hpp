// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include <Kokkos_Core.hpp>
#include <type_traits>

#include "NeoN/core/logging.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/helpers/exceptions.hpp"

// Do not use NEON_LAMBDA or KOKKOS_LAMBDA in headers. Define the kernel in a source file, where a
// lambda is safe, or, for a template that must stay in a header because it takes arbitrary types,
// use a named functor (see detail::ContainerAssignKernel). Under nvcc the host-side call slots of
// an extended lambda are TU-local (anonymous namespace), while the surrounding template code is
// weak and merged once per DSO; if the copy that builds the lambda and the copy that calls it come
// from different TUs, the call goes through an unset slot to 0x0.
// The pre-commit hook no-lambda-kernels-in-headers enforces this rule (for KOKKOS_LAMBDA too).
#ifdef NN_WITH_KOKKOS
#define NEON_LAMBDA KOKKOS_LAMBDA
#define NEON_INLINE_FUNCTION KOKKOS_INLINE_FUNCTION
namespace NeoN
{
// just pull Kokkos::atomic_* functions into NeoN namespace
using Kokkos::atomic_add;
using Kokkos::atomic_sub;
}
#else
#define NEON_LAMBDA [&]
#define NEON_INLINE_FUNCTION inline
namespace NeoN
{
// using atomic_add = [](auto& a, auto b){a+b;};
// using atomic_sub = [](auto& a, auto b){a-b;};
}
#endif

namespace NeoN
{


template<typename ValueType>
class Vector;


// Concept to check if a callable is compatible with void(const NeoN::sizeType)
template<typename Kernel>
concept parallelForKernel = requires(Kernel t, sizeType i) {
    {
        t(i)
    } -> std::same_as<void>;
};


namespace detail
{
/* @brief call f with the concrete executor held by exec
 *
 * Deliberately not std::visit: its dispatch table is a GNU_UNIQUE object the dynamic linker
 * merges process-wide, so a table instantiated in another DSO can route a kernel built here into
 * that DSO's copy of the code. For nvcc extended lambdas (NEON_LAMBDA) the call slot is TU-local,
 * so the foreign copy calls 0x0 (exasim-project/NeoFOAM#410). Direct calls stay in the calling
 * DSO when it is linked with -Bsymbolic-functions.
 */
template<typename F>
void visitExecutor(const Executor& exec, F&& f)
{
    if (const auto* serial = std::get_if<SerialExecutor>(&exec))
    {
        f(*serial);
    }
    else if (const auto* cpu = std::get_if<CPUExecutor>(&exec))
    {
        f(*cpu);
    }
    else
    {
        f(std::get<GPUExecutor>(exec));
    }
}

/* @brief kernel of the container parallelFor: view[i] = kernel(i)
 *
 * A named functor rather than a NEON_LAMBDA, see the note at NEON_LAMBDA's definition.
 */
template<typename ViewType, typename Kernel>
struct ContainerAssignKernel
{
    ViewType view;
    Kernel kernel;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx i) const { view[i] = kernel(i); }
};
}

/* @brief calls fence if a logger is set */
template<typename ExecutorType>
void fenceIfLogger(const ExecutorType& exec)
{
    auto logger = getLogger(exec);
    if (logger != nullptr)
    {
        fence(exec);
    }
}

/* @brief execute parallelFor with concrete executor */
template<typename ExecutorType, parallelForKernel Kernel>
void parallelFor(
    const ExecutorType&, std::pair<localIdx, localIdx> range, const Kernel& kernel, std::string name
)
{
    auto [start, end] = range;

    if constexpr (std::is_same<std::remove_reference_t<ExecutorType>, SerialExecutor>::value)
    {
        for (localIdx i = start; i < end; i++)
        {
            kernel(i);
        }
    }
    else
    {
        using runOn = typename ExecutorType::exec;
        // Pass `kernel` DIRECTLY to Kokkos (do not wrap it in another NEON_LAMBDA). The wrapper
        // makes `kernel`'s type only ever HOST-copied (into the wrapper's closure) and never the
        // type actually device-launched, so nvcc emits no — or, under -O3, a NULL — host copy
        // trampoline (__nv_hdl_wrapper_t::do_copy) for it; the host-side copy then jumps to 0x0
        // and SIGSEGVs. Launching `kernel` directly makes it the device-launched type, forcing
        // nvcc to emit a correct trampoline. See neon-nvcc-extended-lambda-trampoline.
        Kokkos::parallel_for(
            name, Kokkos::RangePolicy<runOn, Kokkos::IndexType<localIdx>>(start, end), kernel
        );
    }
}


/* @brief dispatch parallelFor based on executor variant type */
template<parallelForKernel Kernel>
void parallelFor(
    const NeoN::Executor& exec,
    std::pair<localIdx, localIdx> range,
    const Kernel& kernel,
    std::string name = "parallelFor"
)
{
    detail::visitExecutor(exec, [&](const auto& e) { parallelFor(e, range, kernel, name); });
}

// Concept to check if a callable is compatible with ValueType(const NeoN::sizeType)
template<typename Kernel, typename ValueType>
concept parallelForContainerKernel = requires(Kernel t, ValueType val, sizeType i) {
    {
        t(i)
    } -> std::same_as<ValueType>;
};

template<
    typename Executor,
    template<typename>
    class ContType,
    typename ValueType,
    parallelForContainerKernel<ValueType> Kernel>
void parallelFor(
    const Executor&,
    ContType<ValueType>& container,
    const Kernel& kernel,
    std::string name = "parallelFor"
)
{
    auto view = container.view();
    const auto viewSize = toLocalIdx(view.size());
    if constexpr (std::is_same<std::remove_reference_t<Executor>, SerialExecutor>::value)
    {
        for (localIdx i = 0; i < viewSize; i++)
        {
            view[i] = kernel(i);
        }
    }
    else
    {
        using runOn = typename Executor::exec;
        Kokkos::parallel_for(
            name,
            Kokkos::RangePolicy<runOn>(0, viewSize),
            detail::ContainerAssignKernel<decltype(view), Kernel> {view, kernel}
        );
    }
}

template<
    template<typename>
    class ContType,
    typename ValueType,
    parallelForContainerKernel<ValueType> Kernel>
void parallelFor(ContType<ValueType>& cont, const Kernel& kernel, std::string name = "parallelFor")
{
    detail::visitExecutor(cont.exec(), [&](const auto& e) { parallelFor(e, cont, kernel, name); });
}

template<typename Executor, typename Kernel, typename T>
void parallelReduce(
    [[maybe_unused]] const Executor& exec,
    std::pair<localIdx, localIdx> range,
    const Kernel& kernel,
    T& value
)
{
    auto [start, end] = range;
    if constexpr (std::is_same<std::remove_reference_t<Executor>, SerialExecutor>::value)
    {
        for (localIdx i = start; i < end; i++)
        {
            if constexpr (Kokkos::is_reducer<T>::value)
            {
                kernel(i, value.reference());
            }
            else
            {
                kernel(i, value);
            }
        }
    }
    else
    {
        using runOn = typename Executor::exec;
        Kokkos::parallel_reduce(
            "parallelReduce", Kokkos::RangePolicy<runOn>(start, end), kernel, value
        );
    }
}

template<typename Kernel, typename T>
void parallelReduce(
    const NeoN::Executor& exec, std::pair<localIdx, localIdx> range, const Kernel& kernel, T& value
)
{
    detail::visitExecutor(exec, [&](const auto& e) { parallelReduce(e, range, kernel, value); });
}


template<typename Executor, typename ValueType, typename Kernel, typename T>
void parallelReduce(
    [[maybe_unused]] const Executor& exec, Vector<ValueType>& field, const Kernel& kernel, T& value
)
{
    if constexpr (std::is_same<std::remove_reference_t<Executor>, SerialExecutor>::value)
    {
        localIdx fieldSize = field.size();
        for (localIdx i = 0; i < fieldSize; i++)
        {
            if constexpr (Kokkos::is_reducer<T>::value)
            {
                kernel(i, value.reference());
            }
            else
            {
                kernel(i, value);
            }
        }
    }
    else
    {
        using runOn = typename Executor::exec;
        Kokkos::parallel_reduce(
            "parallelReduce", Kokkos::RangePolicy<runOn>(0, field.size()), kernel, value
        );
    }
}

template<typename ValueType, typename Kernel, typename T>
void parallelReduce(Vector<ValueType>& field, const Kernel& kernel, T& value)
{
    detail::visitExecutor(
        field.exec(), [&](const auto& e) { parallelReduce(e, field, kernel, value); }
    );
}

template<typename Executor, typename Kernel>
void parallelScan(
    [[maybe_unused]] const Executor& exec, std::pair<localIdx, localIdx> range, const Kernel& kernel
)
{
    auto [start, end] = range;
    using runOn = typename Executor::exec;
    Kokkos::parallel_scan("parallelScan", Kokkos::RangePolicy<runOn>(start, end), kernel);
}

template<typename Kernel>
void parallelScan(
    const NeoN::Executor& exec, std::pair<localIdx, localIdx> range, const Kernel& kernel
)
{
    detail::visitExecutor(exec, [&](const auto& e) { parallelScan(e, range, kernel); });
}

template<typename Executor, typename Kernel, typename ReturnType>
void parallelScan(
    [[maybe_unused]] const Executor& exec,
    std::pair<localIdx, localIdx> range,
    const Kernel& kernel,
    ReturnType& returnValue
)
{
    auto [start, end] = range;
    using runOn = typename Executor::exec;
    Kokkos::parallel_scan(
        "parallelScan", Kokkos::RangePolicy<runOn>(start, end), kernel, returnValue
    );
}

template<typename Kernel, typename ReturnType>
void parallelScan(
    const NeoN::Executor& exec,
    std::pair<localIdx, localIdx> range,
    const Kernel& kernel,
    ReturnType& returnValue
)
{
    detail::visitExecutor(
        exec, [&](const auto& e) { parallelScan(e, range, kernel, returnValue); }
    );
}

} // namespace NeoN
