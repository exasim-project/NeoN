// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include <Kokkos_Core.hpp>

#include "NeoN/NeoN.hpp"
#include "NeoN/core/atomicView.hpp"

// all iterations update the same two elements, so a threaded run without atomics loses updates
template<typename ValueType>
struct AccumulateKernel
{
    NeoN::AtomicView<ValueType> sum;
    ValueType value;

    NEON_INLINE_FUNCTION
    void operator()(const NeoN::localIdx) const
    {
        sum[0] += value;
        sum[1] -= value;
    }
};

TEMPLATE_TEST_CASE("atomicView", "[template]", NeoN::scalar, NeoN::Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx n = 100000;
    const auto one = NeoN::one<TestType>();

    NeoN::Vector<TestType> result(exec, 2, NeoN::zero<TestType>());
    const auto sum = NeoN::atomicView(exec, result.view());

    SECTION("functor_" + execName)
    {
        NeoN::parallelFor(exec, {0, n}, AccumulateKernel<TestType> {.sum = sum, .value = one});
    }

    SECTION("lambda_" + execName)
    {
        NeoN::parallelFor(
            exec,
            {0, n},
            NEON_LAMBDA(const NeoN::localIdx) {
                sum[0] += one;
                sum[1] -= one;
            }
        );
    }

    // sums of ones are exact
    const auto resultHost = result.copyToHost();
    const auto resultView = resultHost.view();
    REQUIRE(resultView[0] == NeoN::scalar(n) * one);
    REQUIRE(resultView[1] == NeoN::scalar(-n) * one);
}

TEST_CASE("atomicView Tensor")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx n = 100000;
    // nine different components, so a swapped or skipped component shows
    const NeoN::Tensor value(1, 2, 3, 4, 5, 6, 7, 8, 9);

    NeoN::Vector<NeoN::Tensor> result(exec, 2, NeoN::zero<NeoN::Tensor>());
    const auto sum = NeoN::atomicView(exec, result.view());

    SECTION("lambda_" + execName)
    {
        NeoN::parallelFor(
            exec,
            {0, n},
            NEON_LAMBDA(const NeoN::localIdx) {
                sum[0] += value;
                sum[1] -= value;
            }
        );
    }

    // sums of integers are exact
    const auto resultHost = result.copyToHost();
    const auto resultView = resultHost.view();
    REQUIRE(resultView[0] == NeoN::scalar(n) * value);
    REQUIRE(resultView[1] == NeoN::scalar(-n) * value);
}
