// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "common.hpp"

namespace dsl = NeoN::dsl;

namespace NeoN
{

namespace
{

/* @brief require two assembled linear systems to hold the same matrix values and rhs */
void requireSameSystem(
    const la::LinearSystem<scalar, scalar>& a, const la::LinearSystem<scalar, scalar>& b
)
{
    auto aValues = a.matrix().values().copyToHost();
    auto bValues = b.matrix().values().copyToHost();
    auto aRhs = a.rhs().copyToHost();
    auto bRhs = b.rhs().copyToHost();
    REQUIRE(aValues.size() == bValues.size());
    REQUIRE(aRhs.size() == bRhs.size());
    for (localIdx i = 0; i < static_cast<localIdx>(aValues.size()); ++i)
    {
        REQUIRE(aValues.view()[i] == bValues.view()[i]);
    }
    for (localIdx i = 0; i < static_cast<localIdx>(aRhs.size()); ++i)
    {
        REQUIRE(aRhs.view()[i] == bRhs.view()[i]);
    }
}

} // namespace

TEST_CASE("Equation")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto u = fvcc::VolumeField<scalar>(
        exec, "U", mesh, Vector<scalar>(exec, nCells, 2.0 * one<scalar>()), volBCs
    );
    auto s = fvcc::VolumeField<scalar>(exec, "s", mesh, Vector<scalar>(exec, nCells, 3.0), volBCs);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = fvcc::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = fvcc::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(phi.internalVector(), 1.0);
    fill(gamma.internalVector(), 2.0);

    auto input = Dictionary {
        {"laplacianSchemes",
         Dictionary {
             {"laplacian(gamma,U)",
              TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")})}
         }},
        {"divSchemes",
         Dictionary {{"div(phi,U)", TokenList({std::string("Gauss"), std::string("upwind")})}}}
    };

    SECTION("keeps both sides apart on " + execName)
    {
        auto eqn = dsl::imp::laplacian(gamma, u) - dsl::imp::div(phi, u) == dsl::exp::source(s);

        REQUIRE(eqn.lhs().size() == 2);
        REQUIRE(eqn.rhs().size() == 1);
        REQUIRE(eqn.expression().size() == 3);
    }

    SECTION("assembles as lhs - rhs on " + execName)
    {
        auto eqn = dsl::imp::laplacian(gamma, u) - dsl::imp::div(phi, u) == dsl::exp::source(s);
        auto ref = dsl::imp::laplacian(gamma, u) - dsl::imp::div(phi, u) - dsl::exp::source(s);

        eqn.read(input);
        ref.read(input);

        requireSameSystem(eqn.expression().assemble(mesh, 1.0, 1.0), ref.assemble(mesh, 1.0, 1.0));
    }

    SECTION("lhs assembles without the rhs on " + execName)
    {
        auto eqn = dsl::imp::laplacian(gamma, u) - dsl::imp::div(phi, u) == dsl::exp::source(s);
        auto ref = dsl::imp::laplacian(gamma, u) - dsl::imp::div(phi, u);

        eqn.read(input);
        ref.read(input);

        requireSameSystem(eqn.lhs().assemble(mesh, 1.0, 1.0), ref.assemble(mesh, 1.0, 1.0));
    }

    SECTION("converts implicitly to an Expression on " + execName)
    {
        dsl::Expression<scalar> expr =
            (dsl::imp::laplacian(gamma, u) - dsl::imp::div(phi, u) == dsl::exp::source(s));

        REQUIRE(expr.size() == 3);
    }

    SECTION("accepts every combination of terms on " + execName)
    {
        auto lap = dsl::imp::laplacian(gamma, u);
        auto src = dsl::exp::source(s);
        auto ddt = dsl::imp::ddt(u);
        dsl::Expression<scalar> expr = lap - dsl::imp::div(phi, u);

        // SpatialOperator, TemporalOperator and Expression on either side
        REQUIRE((lap == src).lhs().size() == 1);
        REQUIRE((ddt == src).lhs().temporalOperators().size() == 1);
        REQUIRE((src == ddt).rhs().temporalOperators().size() == 1);
        REQUIRE((expr == src).lhs().size() == 2);
        REQUIRE((src == expr).rhs().size() == 2);
        REQUIRE((expr == expr).expression().size() == 4);
        REQUIRE((ddt + lap == -1.0 * src).rhs().size() == 1);
    }
}

} // namespace NeoN
