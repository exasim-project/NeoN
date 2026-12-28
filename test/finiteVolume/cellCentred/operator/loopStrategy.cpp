// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoN
{

TEST_CASE("loopStrategy keywords")
{
    using fvcc::LoopStrategy;

    SECTION("a trailing keyword is removed from a scheme entry")
    {
        TokenList tokens({std::string("Gauss"), std::string("linear"), std::string("faceBased")});
        REQUIRE(
            fvcc::extractLoopStrategy(tokens, LoopStrategy::cellBased) == LoopStrategy::faceBased
        );
        REQUIRE(tokens.size() == 2);
        REQUIRE(tokens.get<std::string>(1) == "linear");
    }

    SECTION("an entry without a keyword keeps its tokens and gives the fallback")
    {
        TokenList tokens({std::string("Gauss"), std::string("linear")});
        REQUIRE(
            fvcc::extractLoopStrategy(tokens, LoopStrategy::faceBased) == LoopStrategy::faceBased
        );
        REQUIRE(
            fvcc::extractLoopStrategy(tokens, LoopStrategy::cellBased) == LoopStrategy::cellBased
        );
        REQUIRE(tokens.size() == 2);

        TokenList withCoeff({std::string("cellLimited"), std::string("Gauss"), scalar(1)});
        REQUIRE(
            fvcc::extractLoopStrategy(withCoeff, LoopStrategy::faceBased) == LoopStrategy::faceBased
        );
        REQUIRE(withCoeff.size() == 3);

        TokenList empty;
        REQUIRE(
            fvcc::extractLoopStrategy(empty, LoopStrategy::faceBased) == LoopStrategy::faceBased
        );
    }

    SECTION("the global entry of fvSchemes")
    {
        REQUIRE(fvcc::readLoopStrategy(Dictionary {}) == fvcc::defaultLoopStrategy);
        REQUIRE(fvcc::defaultLoopStrategy == LoopStrategy::cellBased);
        REQUIRE(
            fvcc::readLoopStrategy(Dictionary({{"loopStrategy", std::string("faceBased")}}))
            == LoopStrategy::faceBased
        );
        REQUIRE(
            fvcc::readLoopStrategy(Dictionary({{"loopStrategy", std::string("cellBased")}}))
            == LoopStrategy::cellBased
        );
        REQUIRE_THROWS(
            fvcc::readLoopStrategy(Dictionary({{"loopStrategy", std::string("vertexBased")}}))
        );
        REQUIRE(fvcc::toString(LoopStrategy::faceBased) == "faceBased");
        REQUIRE(fvcc::toString(LoopStrategy::cellBased) == "cellBased");
    }
}

TEST_CASE("loopStrategy selection in the operator factories")
{
    using fvcc::LoopStrategy;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);
    auto mesh = create1DUniformMesh(exec, 4);

    SECTION("the trailing keyword overrides the fallback")
    {
        auto grad = fvcc::GradOperatorFactory<Vec3>::create(
            exec,
            mesh,
            TokenList({std::string("Gauss"), std::string("linear"), std::string("faceBased")}),
            LoopStrategy::cellBased
        );
        REQUIRE(grad->loopStrategy() == LoopStrategy::faceBased);

        auto div = fvcc::DivOperatorFactory<scalar>::create(
            exec,
            mesh,
            TokenList({std::string("Gauss"), std::string("upwind"), std::string("cellBased")}),
            LoopStrategy::faceBased
        );
        REQUIRE(div->loopStrategy() == LoopStrategy::cellBased);

        auto lap = fvcc::LaplacianOperatorFactory<scalar>::create(
            exec,
            mesh,
            TokenList(
                {std::string("Gauss"),
                 std::string("linear"),
                 std::string("corrected"),
                 std::string("faceBased")}
            )
        );
        REQUIRE(lap->loopStrategy() == LoopStrategy::faceBased);
    }

    SECTION("without a keyword the fallback, by default cellBased, applies")
    {
        auto grad = fvcc::GradOperatorFactory<Vec3>::create(
            exec, mesh, TokenList({std::string("Gauss"), std::string("linear")})
        );
        REQUIRE(grad->loopStrategy() == LoopStrategy::cellBased);

        auto div = fvcc::DivOperatorFactory<scalar>::create(
            exec,
            mesh,
            TokenList({std::string("Gauss"), std::string("linear")}),
            LoopStrategy::faceBased
        );
        REQUIRE(div->loopStrategy() == LoopStrategy::faceBased);
    }

    SECTION("a Dictionary input reads the key loopStrategy")
    {
        auto div = fvcc::DivOperatorFactory<scalar>::create(
            exec,
            mesh,
            Dictionary(
                {{"DivOperator", std::string("Gauss")},
                 {"surfaceInterpolation", std::string("linear")},
                 {"loopStrategy", std::string("faceBased")}}
            )
        );
        REQUIRE(div->loopStrategy() == LoopStrategy::faceBased);
    }
}

// The cell-based loop builds the cell-to-face stencil of the mesh on first use, the face-based
// loop does not: whether the stencil exists after an operator ran on a fresh mesh shows which
// strategy the fvSchemes dictionary selected.
TEST_CASE("loopStrategy from fvSchemes reaches the operators")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto usedCellBased = [&](const std::string& global, const std::string& entryKeyword)
    {
        auto mesh = create3DUniformMesh(exec, 3, 2, 2, 1.0, 1.0, 1.0);
        fvcc::SurfaceField<scalar> faceFlux(
            exec, "phi", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh)
        );
        fill(faceFlux.internalVector(), 1.0);
        fill(faceFlux.boundaryData().value(), 1.0);
        fvcc::VolumeField<scalar> t(
            exec, "T", mesh, fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh)
        );
        fill(t.internalVector(), 1.0);
        t.correctBoundaryConditions();

        TokenList entry({std::string("Gauss"), std::string("linear")});
        if (!entryKeyword.empty())
        {
            entry.insert(entryKeyword);
        }
        Dictionary fvSchemes;
        fvSchemes.insert("divSchemes", Dictionary({{"div(phi,T)", entry}}));
        if (!global.empty())
        {
            fvSchemes.insert("loopStrategy", global);
        }

        auto divOp = dsl::exp::div(faceFlux, t);
        divOp.read(fvSchemes);
        Vector<scalar> source(exec, mesh.nCells(), 0.0);
        REQUIRE_FALSE(mesh.stencilDB().contains("CellFaces"));
        divOp.explicitOperation(source);
        return mesh.stencilDB().contains("CellFaces");
    };

    REQUIRE(usedCellBased("", ""));                         // built-in default
    REQUIRE_FALSE(usedCellBased("faceBased", ""));          // global entry
    REQUIRE(usedCellBased("faceBased", "cellBased"));       // override of the global entry
    REQUIRE_FALSE(usedCellBased("cellBased", "faceBased")); // override of the global entry
    REQUIRE_FALSE(usedCellBased("", "faceBased"));          // override of the default
}

// SurfaceIntegrate has no scheme entry; it takes the global loopStrategy of fvSchemes.
TEMPLATE_TEST_CASE(
    "SurfaceIntegrate faceBased and cellBased loop strategies agree", "[template]", scalar, Vec3
)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create3DUniformMesh(exec, 4, 3, 2, 1.0, 1.0, 1.0);
    fvcc::SurfaceField<TestType> flux(
        exec, "flux", mesh, fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<TestType>>(mesh)
    );
    Catch::randomizeVector(flux.internalVector());
    Catch::randomizeVector(flux.boundaryData().value());

    auto integrate = [&](const std::string& strategy)
    {
        fvcc::SurfaceIntegrate<TestType> op(flux);
        op.read(Dictionary({{"loopStrategy", strategy}}));
        Vector<TestType> result(exec, mesh.nCells(), zero<TestType>());
        op.explicitOperation(result);
        return result;
    };
    REQUIRE_THAT(integrate("cellBased"), Equals(integrate("faceBased"), RoundOff {}));
}

}
