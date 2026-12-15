// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include <Kokkos_Core.hpp>

#include "NeoN/NeoN.hpp"
#include "NeoN/core/atomicOps.hpp"

// a value whose components differ in size and sign, so a swapped or skipped component shows
template<typename ValueType>
NEON_INLINE_FUNCTION ValueType pattern(NeoN::scalar s);

template<>
NEON_INLINE_FUNCTION NeoN::scalar pattern<NeoN::scalar>(NeoN::scalar s)
{
    return s;
}

template<>
NEON_INLINE_FUNCTION NeoN::Vec3 pattern<NeoN::Vec3>(NeoN::scalar s)
{
    return NeoN::Vec3(s, -s, 2 * s);
}

template<>
NEON_INLINE_FUNCTION NeoN::Tensor pattern<NeoN::Tensor>(NeoN::scalar s)
{
    return NeoN::Tensor(s, -s, 2 * s, -2 * s, 3 * s, -3 * s, 4 * s, -4 * s, 5 * s);
}

// all iterations update the same elements, so a threaded run without atomics loses updates
template<typename ValueType>
struct AccumulateKernel
{
    NeoN::View<ValueType> res;
    NeoN::AtomicOps atomic;
    ValueType value;

    NEON_INLINE_FUNCTION
    void operator()(const NeoN::localIdx) const
    {
        atomic(res[0]) += value;
        atomic(res[1]) -= value;
    }
};

TEMPLATE_TEST_CASE("atomicOps", "[template]", NeoN::scalar, NeoN::Vec3, NeoN::Tensor)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx n = 100000;
    const auto value = pattern<TestType>(1);

    NeoN::Vector<TestType> result(exec, 2, NeoN::zero<TestType>());
    const auto res = result.view();
    const auto atomic = NeoN::atomicOps(exec);

    SECTION("functor_" + execName)
    {
        NeoN::parallelFor(
            exec, {0, n}, AccumulateKernel<TestType> {.res = res, .atomic = atomic, .value = value}
        );
    }

    SECTION("lambda_" + execName)
    {
        NeoN::parallelFor(
            exec,
            {0, n},
            NEON_LAMBDA(const NeoN::localIdx) {
                atomic(res[0]) += value;
                atomic(res[1]) -= value;
            }
        );
    }

    // sums of integers are exact
    const auto resultHost = result.copyToHost();
    const auto resultView = resultHost.view();
    REQUIRE(resultView[0] == pattern<TestType>(NeoN::scalar(n)));
    REQUIRE(resultView[1] == pattern<TestType>(-NeoN::scalar(n)));
}

TEMPLATE_TEST_CASE("atomicOps max and min", "[template]", NeoN::scalar, NeoN::Vec3, NeoN::Tensor)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx n = 100000;

    NeoN::Vector<TestType> result(exec, 2, NeoN::zero<TestType>());
    const auto res = result.view();
    const auto atomic = NeoN::atomicOps(exec);

    SECTION("lambda_" + execName)
    {
        NeoN::parallelFor(
            exec,
            {0, n},
            NEON_LAMBDA(const NeoN::localIdx i) {
                const auto value = pattern<TestType>(NeoN::scalar(i));
                atomic(res[0]).max(value);
                atomic(res[1]).min(value);
            }
        );
    }

    // each component is linear in i and starts at zero: its extremes are those of i = 0 and n - 1
    const auto first = pattern<TestType>(0);
    const auto last = pattern<TestType>(NeoN::scalar(n - 1));
    const auto resultHost = result.copyToHost();
    const auto resultView = resultHost.view();
    REQUIRE(resultView[0] == NeoN::maxOf(first, last));
    REQUIRE(resultView[1] == NeoN::minOf(first, last));
}
