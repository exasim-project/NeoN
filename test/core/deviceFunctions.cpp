// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include <cmath>
#include <cstdlib>

#include "NeoN/core/deviceFunctions.hpp"

// A global using-directive must not make the C math functions ambiguous: nvcc's host stub calls
// sqrt(double), fabs(double), ... unqualified at global scope after the translation unit.
using namespace NeoN;

namespace
{
double globalMath(double a) { return sqrt(a) + fabs(-a) + pow(a, 2.0) + tanh(0.0) + fmin(a, 1.0); }
int globalIntMath(int i) { return abs(i) + min(i, 2) + max(i, 3); }
}

TEST_CASE("deviceFunctions")
{
    SECTION("global calls with using namespace NeoN")
    {
        REQUIRE(globalMath(4.0) == 2.0 + 4.0 + 16.0 + 0.0 + 1.0);
        REQUIRE(globalIntMath(-1) == 1 - 1 + 3);
    }

    SECTION("NeoN:: forwards to Kokkos")
    {
        REQUIRE(NeoN::sqrt(9.0) == 3.0);
        REQUIRE(NeoN::abs(-2) == 2);
        REQUIRE(NeoN::fabs(-2.5) == 2.5);
        REQUIRE(NeoN::fmin(1.0, 2.0) == 1.0);
        REQUIRE(NeoN::pow(2.0, 3.0) == 8.0);
        REQUIRE(NeoN::tanh(0.0) == 0.0);
        REQUIRE(NeoN::min(1, 2) == 1);
        REQUIRE(NeoN::max(1.0, 2.0) == 2.0);
    }
}
