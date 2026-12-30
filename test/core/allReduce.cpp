// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <array>
#include <span>

#include <catch2/catch_test_macros.hpp>

#include "NeoN/core/mpi/operators.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"

using namespace NeoN;

// mpi::allReduce(value, op) and mpi::allReduce(span, op) exist in every build: with MPI the test
// runs on several ranks and checks the reduced values, without MPI it checks they stay unchanged.
TEST_CASE("allReduce")
{
#ifdef NF_WITH_MPI_SUPPORT
    mpi::Environment env;
    const auto nRanks = static_cast<scalar>(env.sizeRank());
    const auto rank = static_cast<scalar>(env.rank());
#else
    const scalar nRanks = 1.0;
    const scalar rank = 0.0;
#endif
    // rank r contributes r + 1: the sum is n(n + 1)/2, the maximum n and the minimum 1
    const scalar sum = nRanks * (nRanks + 1.0) / 2.0;

    SECTION("single value")
    {
        scalar valueSum = rank + 1.0;
        scalar valueMax = rank + 1.0;
        scalar valueMin = rank + 1.0;
        mpi::allReduce(valueSum, mpi::ReduceOp::Sum);
        mpi::allReduce(valueMax, mpi::ReduceOp::Max);
        mpi::allReduce(valueMin, mpi::ReduceOp::Min);
        REQUIRE(valueSum == sum);
        REQUIRE(valueMax == nRanks);
        REQUIRE(valueMin == 1.0);
    }

    SECTION("integer value")
    {
        int value = static_cast<int>(rank) + 1;
        mpi::allReduce(value, mpi::ReduceOp::Sum);
        REQUIRE(value == static_cast<int>(sum));
    }

    SECTION("Vec3 per component")
    {
        Vec3 value {rank + 1.0, -(rank + 1.0), 2.0};
        mpi::allReduce(value, mpi::ReduceOp::Max);
        REQUIRE(value == Vec3 {nRanks, -1.0, 2.0});
    }

    SECTION("span of values")
    {
        std::array<scalar, 2> values {rank + 1.0, -(rank + 1.0)};
        mpi::allReduce(std::span(values), mpi::ReduceOp::Max);
        REQUIRE(values[0] == nRanks);
        REQUIRE(values[1] == -1.0);

        scalar sums[2] = {rank + 1.0, 2.0 * (rank + 1.0)};
        mpi::allReduce(std::span(sums), mpi::ReduceOp::Sum);
        REQUIRE(sums[0] == sum);
        REQUIRE(sums[1] == 2.0 * sum);
    }
}
