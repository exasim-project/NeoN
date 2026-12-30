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

namespace
{

/* @brief fvSchemes with an optional top-level strategy and optional strategy entries in
 * divSchemes and laplacianSchemes; an empty string leaves the entry out
 */
Dictionary
makeSchemes(const std::string& global, const std::string& div, const std::string& lap = "")
{
    Dictionary divSchemes({{"div(phi,T)", TokenList({std::string("Gauss"), std::string("linear")})}}
    );
    Dictionary lapSchemes(
        {{"laplacian(gamma,T)",
          TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")})}}
    );
    Dictionary fvSchemes;
    if (!global.empty()) fvSchemes.insert("strategy", global);
    if (!div.empty()) divSchemes.insert("strategy", div);
    if (!lap.empty()) lapSchemes.insert("strategy", lap);
    fvSchemes.insert("divSchemes", divSchemes);
    fvSchemes.insert("laplacianSchemes", lapSchemes);
    return fvSchemes;
}

}

TEST_CASE("loopStrategy lookup in fvSchemes")
{
    using fvcc::LoopStrategy;
    constexpr auto face = LoopStrategy::faceBased;
    constexpr auto cell = LoopStrategy::cellBased;

    SECTION("the subdictionary entry beats the top-level entry beats the default")
    {
        REQUIRE(fvcc::DEFAULT_LOOP_STRATEGY == cell);
        REQUIRE(fvcc::readLoopStrategy(Dictionary {}) == cell);
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("", ""), "divSchemes") == cell);
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("faceBased", ""), "divSchemes") == face);
        REQUIRE(
            fvcc::readLoopStrategy(makeSchemes("faceBased", "cellBased"), "divSchemes") == cell
        );
        REQUIRE(
            fvcc::readLoopStrategy(makeSchemes("cellBased", "faceBased"), "divSchemes") == face
        );
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("", "faceBased"), "divSchemes") == face);
        // the entry of another subdictionary does not apply
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("", "faceBased"), "laplacianSchemes") == cell);
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("", "faceBased"), "gradSchemes") == cell);
        // without a subdictionary only the top level counts
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("", "faceBased")) == cell);
        REQUIRE(fvcc::readLoopStrategy(makeSchemes("faceBased", "")) == face);
    }

    SECTION("the fused operators take divSchemes, then laplacianSchemes, then the top level")
    {
        REQUIRE(fvcc::readFusedLoopStrategy(makeSchemes("", "", "")) == cell);
        REQUIRE(fvcc::readFusedLoopStrategy(makeSchemes("faceBased", "", "")) == face);
        REQUIRE(fvcc::readFusedLoopStrategy(makeSchemes("cellBased", "", "faceBased")) == face);
        REQUIRE(
            fvcc::readFusedLoopStrategy(makeSchemes("faceBased", "cellBased", "faceBased")) == cell
        );
        REQUIRE(fvcc::readFusedLoopStrategy(makeSchemes("cellBased", "faceBased", "")) == face);
    }

    SECTION("the per-entry override strategy(<entry>) beats the subdictionary entry")
    {
        auto schemes = makeSchemes("cellBased", "cellBased", "cellBased");
        schemes.subDict("divSchemes").insert("strategy(div(phi,T))", std::string("faceBased"));
        REQUIRE(fvcc::readLoopStrategy(schemes, "divSchemes", "div(phi,T)") == face);
        // other entries and calls without an entry name keep the subdictionary strategy
        REQUIRE(fvcc::readLoopStrategy(schemes, "divSchemes", "div(phi,U)") == cell);
        REQUIRE(fvcc::readLoopStrategy(schemes, "divSchemes") == cell);
        // the override applies only in its own subdictionary
        REQUIRE(fvcc::readLoopStrategy(schemes, "laplacianSchemes", "div(phi,T)") == cell);

        auto faceSchemes = makeSchemes("faceBased", "");
        faceSchemes.insert(
            "gradSchemes", Dictionary({{"strategy(grad(U))", std::string("cellBased")}})
        );
        REQUIRE(fvcc::readLoopStrategy(faceSchemes, "gradSchemes", "grad(U)") == cell);
        REQUIRE(fvcc::readLoopStrategy(faceSchemes, "gradSchemes", "grad(p)") == face);
        REQUIRE_THROWS(fvcc::readLoopStrategy(
            Dictionary({{"gradSchemes", Dictionary({{"strategy(grad(U))", std::string("x")}})}}),
            "gradSchemes",
            "grad(U)"
        ));
    }

    SECTION("the fused operators take the div override, then the laplacian override")
    {
        auto schemes = makeSchemes("cellBased", "cellBased", "cellBased");
        REQUIRE(fvcc::readFusedLoopStrategy(schemes, "div(phi,T)", "laplacian(gamma,T)") == cell);
        schemes.subDict("laplacianSchemes")
            .insert("strategy(laplacian(gamma,T))", std::string("faceBased"));
        REQUIRE(fvcc::readFusedLoopStrategy(schemes, "div(phi,T)", "laplacian(gamma,T)") == face);
        schemes.subDict("divSchemes").insert("strategy(div(phi,T))", std::string("cellBased"));
        REQUIRE(fvcc::readFusedLoopStrategy(schemes, "div(phi,T)", "laplacian(gamma,T)") == cell);
    }

    SECTION("an unknown value throws")
    {
        REQUIRE_THROWS(fvcc::readLoopStrategy(makeSchemes("vertexBased", "")));
        REQUIRE_THROWS(fvcc::readLoopStrategy(makeSchemes("", "vertexBased"), "divSchemes"));
        REQUIRE_THROWS(fvcc::readFusedLoopStrategy(makeSchemes("", "", "vertexBased")));
        REQUIRE(fvcc::toString(face) == "faceBased");
        REQUIRE(fvcc::toString(cell) == "cellBased");
    }
}

TEST_CASE("loopStrategy selection in the operator factories")
{
    using fvcc::LoopStrategy;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);
    auto mesh = create1DUniformMesh(exec, 4);

    SECTION("the strategy argument, by default cellBased")
    {
        const TokenList gaussLinear({std::string("Gauss"), std::string("linear")});
        REQUIRE(
            fvcc::GradOperatorFactory<Vec3>::create(exec, mesh, gaussLinear)->loopStrategy()
            == LoopStrategy::cellBased
        );
        REQUIRE(
            fvcc::GradOperatorFactory<Vec3>::create(
                exec, mesh, gaussLinear, LoopStrategy::faceBased
            )
                ->loopStrategy()
            == LoopStrategy::faceBased
        );
        REQUIRE(
            fvcc::DivOperatorFactory<scalar>::create(
                exec, mesh, gaussLinear, LoopStrategy::faceBased
            )
                ->loopStrategy()
            == LoopStrategy::faceBased
        );
        auto lap = fvcc::LaplacianOperatorFactory<scalar>::create(
            exec,
            mesh,
            TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")}),
            LoopStrategy::faceBased
        );
        REQUIRE(lap->loopStrategy() == LoopStrategy::faceBased);
    }

    SECTION("a Dictionary input reads the key strategy")
    {
        auto div = fvcc::DivOperatorFactory<scalar>::create(
            exec,
            mesh,
            Dictionary(
                {{"DivOperator", std::string("Gauss")},
                 {"surfaceInterpolation", std::string("linear")},
                 {"strategy", std::string("faceBased")}}
            )
        );
        REQUIRE(div->loopStrategy() == LoopStrategy::faceBased);
    }

    SECTION("a trailing faceBased or cellBased token is not a strategy")
    {
        // cellLimited skips trailing words before its coefficient, so the entries parse; the
        // trailing word does not change the strategy
        auto withFaceBased = fvcc::GradOperatorFactory<Vec3>::create(
            exec,
            mesh,
            TokenList(
                {std::string("cellLimited"),
                 std::string("Gauss"),
                 std::string("linear"),
                 std::string("faceBased")}
            )
        );
        REQUIRE(withFaceBased->loopStrategy() == LoopStrategy::cellBased);
        auto withCellBased = fvcc::GradOperatorFactory<Vec3>::create(
            exec,
            mesh,
            TokenList(
                {std::string("cellLimited"),
                 std::string("Gauss"),
                 std::string("linear"),
                 std::string("cellBased")}
            ),
            LoopStrategy::faceBased
        );
        REQUIRE(withCellBased->loopStrategy() == LoopStrategy::faceBased);
    }
}

// The cell-based loop builds the cell-to-face stencil of the mesh on first use, the face-based
// loop does not: whether the stencil exists after an operator ran on a fresh mesh shows which
// strategy the fvSchemes dictionary selected.
TEST_CASE("loopStrategy from fvSchemes reaches the operators")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto usedCellBased = [&](const Dictionary& fvSchemes)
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

        auto divOp = dsl::exp::div(faceFlux, t);
        divOp.read(fvSchemes);
        Vector<scalar> source(exec, mesh.nCells(), 0.0);
        REQUIRE_FALSE(mesh.stencilDB().contains("CellFaces"));
        divOp.explicitOperation(source);
        return mesh.stencilDB().contains("CellFaces");
    };

    REQUIRE(usedCellBased(makeSchemes("", "")));                         // default
    REQUIRE_FALSE(usedCellBased(makeSchemes("faceBased", "")));          // top level
    REQUIRE(usedCellBased(makeSchemes("faceBased", "cellBased")));       // divSchemes wins
    REQUIRE_FALSE(usedCellBased(makeSchemes("cellBased", "faceBased"))); // divSchemes wins
    REQUIRE_FALSE(usedCellBased(makeSchemes("", "faceBased")));          // divSchemes
    REQUIRE(usedCellBased(makeSchemes("", "", "faceBased")));            // not laplacianSchemes

    // the per-entry override selects the strategy of this one operator
    auto faceForT = makeSchemes("", "cellBased");
    faceForT.subDict("divSchemes").insert("strategy(div(phi,T))", std::string("faceBased"));
    REQUIRE_FALSE(usedCellBased(faceForT));
    auto faceForU = makeSchemes("", "cellBased");
    faceForU.subDict("divSchemes").insert("strategy(div(phi,U))", std::string("faceBased"));
    REQUIRE(usedCellBased(faceForU));
}

// SurfaceIntegrate has no scheme entry; it takes the top-level strategy of fvSchemes.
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
        op.read(Dictionary({{"strategy", strategy}}));
        Vector<TestType> result(exec, mesh.nCells(), zero<TestType>());
        op.explicitOperation(result);
        return result;
    };
    REQUIRE_THAT(integrate("cellBased"), Equals(integrate("faceBased"), RoundOff {}));
}

}
