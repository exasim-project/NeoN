// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"


namespace fvcc = NeoN::finiteVolume::cellCentred;

using Operator = NeoN::dsl::Operator;
using NeoN::toLocalIdx;

namespace NeoN
{

auto MAKE_FV_SCHEMES = []()
{
    NeoN::Dictionary fvSchemes;
    NeoN::Dictionary divSchemes;
    divSchemes.insert(
        "div(faceFlux,phi)", NeoN::TokenList({std::string("Gauss"), std::string("linear")})
    );
    fvSchemes.insert("divSchemes", divSchemes);

    NeoN::Dictionary lapSchemes;
    lapSchemes.insert(
        "laplacian(gamma,phi)",
        NeoN::TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")})
    );
    fvSchemes.insert("laplacianSchemes", lapSchemes);
    return fvSchemes;
};

TEMPLATE_TEST_CASE("Div + Laplacian Operator ", "[template]", NeoN::Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh);

    fvcc::VolumeField<TestType> phi(exec, "phi", mesh, volBCs);
    NeoN::fill(phi.internalVector(), NeoN::one<TestType>());
    NeoN::fill(phi.boundaryData().value(), NeoN::zero<TestType>());
    phi.correctBoundaryConditions();

    auto fvSchemes = MAKE_FV_SCHEMES();

    fvcc::SurfaceField<NeoN::scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    NeoN::fill(faceFlux.internalVector(), 1.0);

    fvcc::SurfaceField<NeoN::scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    NeoN::fill(gamma.internalVector(), 1.0);

    auto expr = NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi);

    expr.read(fvSchemes);

    auto t = NeoN::scalar(1.0);
    auto dt = NeoN::scalar(1.0);

    SECTION("Can assemble to scalar matrix with rhs<Vec3>")
    {
        auto ls = expr.template assemble<NeoN::scalar>(mesh, t, dt);

        // Matrix coefficients are scalar; rhs values are Vec3.
        static_assert(std::is_same_v<
                      std::decay_t<decltype(ls.matrix().values())>,
                      NeoN::Vector<NeoN::scalar>>);
        static_assert(std::is_same_v<std::decay_t<decltype(ls.rhs())>, NeoN::Vector<NeoN::Vec3>>);

        // Assembly must have produced non-zero matrix entries.
        auto matHost = ls.matrix().values().copyToHost();
        auto matView = matHost.view();
        NeoN::scalar matAbsSum = 0.0;
        for (localIdx i = 0; i < toLocalIdx(matView.size()); ++i)
        {
            matAbsSum += std::abs(matView[i]);
        }
        REQUIRE(matAbsSum > 0.0);
    }

    SECTION("Can assemble to Vec3 matrix with rhs<Vec3>")
    {
        auto ls = expr.template assemble<NeoN::Vec3>(mesh, t, dt);

        // Matrix coefficients and rhs values are both Vec3.
        static_assert(std::is_same_v<
                      std::decay_t<decltype(ls.matrix().values())>,
                      NeoN::Vector<NeoN::Vec3>>);
        static_assert(std::is_same_v<std::decay_t<decltype(ls.rhs())>, NeoN::Vector<NeoN::Vec3>>);

        // Assembly must have produced non-zero matrix entries.
        auto matHost = ls.matrix().values().copyToHost();
        auto matView = matHost.view();
        NeoN::scalar matMagSum = 0.0;
        for (localIdx i = 0; i < toLocalIdx(matView.size()); ++i)
        {
            matMagSum += mag(matView[i]);
        }
        REQUIRE(matMagSum > 0.0);
    }

#if NF_WITH_GINKGO
    SECTION("Can solve with multiple RHS")
    {
        auto ls = expr.template assemble<NeoN::scalar>(mesh, t, dt);
        fill(ls.rhs(), 2.0 * one<Vec3>());

        Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Gmres"},
             {"criteria", Dictionary {{{"iteration", 200}, {"relative_residual_norm", 1e-7}}}}}
        };

        auto solver = NeoN::la::Solver(exec, solverDict);
        Vector<Vec3> x(exec, mesh.nCells(), zero<Vec3>());
        auto solverStats = solver.solve(ls, x);

        REQUIRE(solverStats.entries.size() == 3); // one entry per Vec3 component
        const auto& stats = solverStats.entries[0];

        // The solver must have iterated at least once.
        REQUIRE(stats.numIter > 0);

        // Residual should not have grown.
        REQUIRE(stats.finalResNorm <= stats.initResNorm);

        // x should be non-zero after solving.
        auto xHost = x.copyToHost();
        auto xView = xHost.view();
        NeoN::scalar xMagSum = 0.0;
        for (localIdx i = 0; i < toLocalIdx(xView.size()); ++i)
        {
            xMagSum += mag(xView[i]);
        }
        REQUIRE(xMagSum > 0.0);
    }
#endif // NF_WITH_GINKGO
}

// The fused operator takes the strategy entry of divSchemes, else of laplacianSchemes, else the
// top-level strategy. Both strategies agree to round-off with each other and with the
// un-fused operators, for a flux of both signs and non-uniform operator coefficients.
TEMPLATE_TEST_CASE(
    "GaussGreenDivLaplacian faceBased and cellBased loop strategies agree",
    "[template]",
    NeoN::scalar,
    NeoN::Vec3
)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create3DUniformMesh(exec, 4, 3, 2, 1.0, 1.0, 1.0);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh);

    fvcc::VolumeField<TestType> phi(exec, "phi", mesh, volBCs);
    Catch::randomizeVector(phi);
    phi.correctBoundaryConditions();

    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    Catch::randomizeVector(faceFlux.internalVector());
    Catch::randomizeVector(faceFlux.boundaryData().value());
    auto fluxV = faceFlux.internalVector().view();
    parallelFor(
        exec, {0, mesh.nInternalFaces()}, NEON_LAMBDA(const localIdx i) { fluxV[i] -= scalar(1.5); }
    );

    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    Catch::randomizeVector(gamma.internalVector());
    Catch::randomizeVector(gamma.boundaryData().value());

    Vector<scalar> coeffA(exec, mesh.nCells());
    Vector<scalar> coeffB(exec, mesh.nCells());
    Catch::randomizeVector(coeffA);
    Catch::randomizeVector(coeffB);

    // an empty strategy string leaves the entry out
    auto makeSchemes = [](std::string div, std::string lap, std::string global)
    {
        const std::string g = "Gauss", up = "upwind", lin = "linear", unc = "uncorrected";
        NeoN::Dictionary divSchemes {{"div(faceFlux,phi)", TokenList({g, up})}};
        NeoN::Dictionary lapSchemes {{"laplacian(gamma,phi)", TokenList({g, lin, unc})}};
        NeoN::Dictionary fvSchemes;
        if (!div.empty()) divSchemes.insert("strategy", div);
        if (!lap.empty()) lapSchemes.insert("strategy", lap);
        if (!global.empty()) fvSchemes.insert("strategy", global);
        fvSchemes.insert("divSchemes", divSchemes);
        fvSchemes.insert("laplacianSchemes", lapSchemes);
        return fvSchemes;
    };
    // assembles the fused and the un-fused operators
    auto assemble = [&](const NeoN::Dictionary& fvSchemes)
    {
        dsl::SpatialOperator<TestType> divOp = dsl::imp::div(faceFlux, phi);
        dsl::SpatialOperator<TestType> lapOp = dsl::imp::laplacian(gamma, phi);
        divOp.getCoefficient() = dsl::Coeff(coeffA);
        lapOp.getCoefficient() = dsl::Coeff(coeffB);
        divOp.read(fvSchemes);
        lapOp.read(fvSchemes);
        dsl::SpatialOperator<TestType> fusedOp =
            fvcc::GaussGreenDivLaplacian<TestType>(exec, divOp.getConfig(), lapOp.getConfig());
        fusedOp.read(fvSchemes);

        auto lsFused = la::createEmptyLinearSystem<TestType>(mesh);
        fusedOp.implicitOperation(lsFused);
        auto lsUnfused = la::createEmptyLinearSystem<TestType>(mesh);
        divOp.implicitOperation(lsUnfused);
        lapOp.implicitOperation(lsUnfused);
        return std::pair(lsFused, lsUnfused);
    };

    const auto [faceBased, faceBasedUnfused] =
        assemble(makeSchemes("faceBased", "cellBased", "cellBased"));
    const auto [cellBased, cellBasedUnfused] = assemble(makeSchemes("", "cellBased", "faceBased"));

    REQUIRE_THAT(cellBased.matrix().values(), Equals(faceBased.matrix().values(), RoundOff {}));
    REQUIRE_THAT(cellBased.rhs(), Equals(faceBased.rhs(), RoundOff {}));
    REQUIRE_THAT(
        faceBasedUnfused.matrix().values(), Equals(faceBased.matrix().values(), RoundOff {})
    );
    REQUIRE_THAT(
        cellBasedUnfused.matrix().values(), Equals(cellBased.matrix().values(), RoundOff {})
    );
    REQUIRE_THAT(cellBasedUnfused.rhs(), Equals(cellBased.rhs(), RoundOff {}));
}

// The fused ddt+div+Laplacian (BDF1, internal faces) takes its strategy like
// GaussGreenDivLaplacian; both strategies agree to round-off.
TEMPLATE_TEST_CASE(
    "GaussGreenDdtDivLaplacian faceBased and cellBased loop strategies agree",
    "[template]",
    NeoN::scalar,
    NeoN::Vec3
)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    NeoN::Database db;
    auto mesh = create3DUniformMesh(exec, 4, 3, 2, 1.0, 1.0, 1.0);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);

    // the operator reads the old time level, so the field lives in a collection
    fvcc::VectorCollection& fieldCollection = fvcc::VectorCollection::instance(db, "fields");
    auto createPhi = [&](NeoN::Database& database)
    {
        fvcc::VolumeField<TestType> vf(
            exec,
            "phi",
            mesh,
            NeoN::Field<TestType>(
                exec,
                Vector<TestType>(exec, mesh.nCells(), one<TestType>()),
                mesh.boundaryMesh().offset()
            ),
            fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh),
            database,
            "",
            ""
        );
        return NeoN::Document(
            {{"name", vf.name},
             {"timeIndex", std::int64_t(1)},
             {"iterationIndex", std::int64_t(0)},
             {"subCycleIndex", std::int64_t(0)},
             {"field", vf}},
            fvcc::validateVectorDoc
        );
    };
    auto& phi = fieldCollection.registerVector<fvcc::VolumeField<TestType>>(createPhi);
    Catch::randomizeVector(phi);
    phi.correctBoundaryConditions();
    Catch::randomizeVector(oldTime(phi).internalVector());

    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    Catch::randomizeVector(faceFlux.internalVector());
    auto fluxV = faceFlux.internalVector().view();
    parallelFor(
        exec, {0, mesh.nInternalFaces()}, NEON_LAMBDA(const localIdx i) { fluxV[i] -= scalar(1.5); }
    );
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    Catch::randomizeVector(gamma.internalVector());

    auto assemble = [&](const std::string& strategy)
    {
        NeoN::Dictionary fvSchemes;
        fvSchemes.insert(
            "divSchemes",
            NeoN::Dictionary {
                {"strategy", strategy},
                {"div(faceFlux,phi)", NeoN::TokenList({std::string("Gauss"), std::string("upwind")})
                }
            }
        );
        fvSchemes.insert(
            "laplacianSchemes",
            NeoN::Dictionary {
                {"laplacian(gamma,phi)",
                 NeoN::TokenList(
                     {std::string("Gauss"), std::string("linear"), std::string("uncorrected")}
                 )}
            }
        );
        dsl::SpatialOperator<TestType> divOp = dsl::imp::div(faceFlux, phi);
        dsl::SpatialOperator<TestType> lapOp = dsl::imp::laplacian(gamma, phi);
        fvcc::GaussGreenDdtDivLaplacian<TestType> op(exec, divOp.getConfig(), lapOp.getConfig());
        op.read(fvSchemes);
        auto ls = la::createEmptyLinearSystem<TestType>(mesh);
        op.implicitOperation(ls, scalar(0), scalar(0.1));
        return ls;
    };

    const auto faceBased = assemble("faceBased");
    const auto cellBased = assemble("cellBased");
    REQUIRE_THAT(cellBased.matrix().values(), Equals(faceBased.matrix().values(), RoundOff {}));
    REQUIRE_THAT(cellBased.rhs(), Equals(faceBased.rhs(), RoundOff {}));
}

// The fused div+Laplacian (dsl::optimize) must add the implicit slip/symmetry per-component
// diagonal (diagCmpt) exactly like the un-fused Laplacian; without it the normal damping of the
// transform BC is lost.
TEST_CASE("Div + Laplacian implicit transform diagCmpt matches unfused")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    std::vector<fvcc::VolumeBoundary<Vec3>> bcs;
    for (localIdx patchID = 0; patchID < mesh.nBoundaries(); ++patchID)
    {
        bcs.push_back(fvcc::VolumeBoundary<Vec3>(
            mesh, Dictionary({{"type", std::string("slip")}, {"implicit", true}}), patchID
        ));
    }
    fvcc::VolumeField<Vec3> phi(exec, "phi", mesh, bcs);
    NeoN::fill(phi.internalVector(), Vec3(1.0, -0.5, 0.25));
    phi.correctBoundaryConditions();

    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    NeoN::fill(faceFlux.internalVector(), 1.0);
    NeoN::fill(faceFlux.boundaryData().value(), 0.0);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    NeoN::fill(gamma.internalVector(), 2.0);
    NeoN::fill(gamma.boundaryData().value(), 2.0);

    // the fused operator needs an upwind-type div scheme
    auto fvSchemes = MAKE_FV_SCHEMES();
    NeoN::Dictionary divSchemes;
    divSchemes.insert(
        "div(faceFlux,phi)", NeoN::TokenList({std::string("Gauss"), std::string("upwind")})
    );
    fvSchemes.insert("divSchemes", divSchemes);
    auto t = scalar(1.0);
    auto dt = scalar(1.0);

    auto unfused = NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi);
    unfused.read(fvSchemes);
    auto fused = NeoN::dsl::optimize(
        NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi)
    );
    fused.read(fvSchemes);
    REQUIRE(fused.size() < unfused.size()); // the optimizer fused the two operators

    auto lsU = unfused.template assemble<scalar>(mesh, t, dt);
    auto lsF = fused.template assemble<scalar>(mesh, t, dt);
    REQUIRE(lsU.diagCmpt());
    REQUIRE(lsF.diagCmpt());
    REQUIRE_THAT(*lsF.diagCmpt(), Equals(*lsU.diagCmpt(), Approx {1e-12}));
    REQUIRE_THAT(lsF.matrix().values(), Equals(lsU.matrix().values(), Approx {1e-12}));
}

// The fused div+Laplacian must record its boundary diagonal contribution in boundaryMatrix exactly
// like the un-fused operators (diag -= x, boundaryMatrix += x): removeBoundaryContributions adds
// boundaryMatrix back to the diagonal, and an earlier operator's contribution on a face is kept.
TEST_CASE("Div + Laplacian boundaryMatrix matches unfused")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    // Dirichlet on one patch (Laplacian part), Neumann on the other (div part)
    std::vector<fvcc::VolumeBoundary<scalar>> bcs;
    bcs.push_back(fvcc::VolumeBoundary<scalar>(
        mesh, Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", scalar(0.5)}}), 0
    ));
    bcs.push_back(fvcc::VolumeBoundary<scalar>(
        mesh,
        Dictionary({{"type", std::string("fixedGradient")}, {"fixedGradient", scalar(1.0)}}),
        1
    ));
    fvcc::VolumeField<scalar> phi(exec, "phi", mesh, bcs);
    NeoN::fill(phi.internalVector(), 1.0);
    phi.correctBoundaryConditions();

    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    NeoN::fill(faceFlux.internalVector(), 1.0);
    NeoN::fill(faceFlux.boundaryData().value(), 1.0);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    NeoN::fill(gamma.internalVector(), 2.0);
    NeoN::fill(gamma.boundaryData().value(), 2.0);

    // the fused operator needs an upwind-type div scheme
    auto fvSchemes = MAKE_FV_SCHEMES();
    NeoN::Dictionary divSchemes;
    divSchemes.insert(
        "div(faceFlux,phi)", NeoN::TokenList({std::string("Gauss"), std::string("upwind")})
    );
    fvSchemes.insert("divSchemes", divSchemes);
    auto t = scalar(1.0);
    auto dt = scalar(1.0);

    SECTION("assembled system on " + execName)
    {
        auto unfused = NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi);
        unfused.read(fvSchemes);
        auto fused = NeoN::dsl::optimize(
            NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi)
        );
        fused.read(fvSchemes);
        REQUIRE(fused.size() < unfused.size()); // the optimizer fused the two operators

        auto lsU = unfused.template assemble<scalar>(mesh, t, dt);
        auto lsF = fused.template assemble<scalar>(mesh, t, dt);
        REQUIRE_THAT(
            lsF.boundaryMatrix().values(), Equals(lsU.boundaryMatrix().values(), Approx {1e-12})
        );
        REQUIRE_THAT(lsF.matrix().values(), Equals(lsU.matrix().values(), Approx {1e-12}));

        auto lsUNoBnd = la::removeBoundaryContributions(lsU);
        auto lsFNoBnd = la::removeBoundaryContributions(lsF);
        REQUIRE_THAT(lsFNoBnd.matrix().diag(), Equals(lsUNoBnd.matrix().diag(), Approx {1e-12}));
    }

    SECTION("boundary contributions accumulate on top of an earlier operator on " + execName)
    {
        dsl::SpatialOperator<scalar> divOp = dsl::imp::div(faceFlux, phi);
        dsl::SpatialOperator<scalar> lapOp = dsl::imp::laplacian(gamma, phi);
        divOp.read(fvSchemes);
        lapOp.read(fvSchemes);
        dsl::SpatialOperator<scalar> fusedOp =
            fvcc::GaussGreenDivLaplacian<scalar>(exec, divOp.getConfig(), lapOp.getConfig());
        fusedOp.read(fvSchemes);

        auto lsU = la::createEmptyLinearSystem<scalar>(mesh);
        lapOp.implicitOperation(lsU);
        divOp.implicitOperation(lsU);
        lapOp.implicitOperation(lsU);

        auto lsF = la::createEmptyLinearSystem<scalar>(mesh);
        lapOp.implicitOperation(lsF);
        fusedOp.implicitOperation(lsF);

        REQUIRE_THAT(
            lsF.boundaryMatrix().values(), Equals(lsU.boundaryMatrix().values(), Approx {1e-12})
        );
        REQUIRE_THAT(lsF.boundaryRhs(), Equals(lsU.boundaryRhs(), Approx {1e-12}));
    }
}

// The fused div+Laplacian must assemble the same system as the un-fused div and Laplacian for every
// boundary type and both flow directions on each patch. The tests above use outflow (or no flux) on
// every boundary face, which leaves the inflow branch of the fused boundary kernel unchecked.
TEST_CASE("Div + Laplacian fused matches unfused for inflow and outflow boundaries")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // fixedValue, fixedGradient and zeroGradient (a fixedGradient of 0) on each patch
    auto makeBoundaryDict = [](const int type)
    {
        if (type == 0)
        {
            return Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", scalar(0.5)}});
        }
        const scalar gradient = type == 1 ? scalar(1.0) : scalar(0.0);
        return Dictionary({{"type", std::string("fixedGradient")}, {"fixedGradient", gradient}});
    };
    const int type0 = GENERATE(0, 1, 2);
    const int type1 = GENERATE(0, 1, 2);
    // outward boundary flux on each patch: positive is outflow, negative is inflow
    const scalar flux0 = GENERATE(scalar(1.0), scalar(-1.0));
    const scalar flux1 = GENERATE(scalar(1.0), scalar(-1.0));

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    std::vector<fvcc::VolumeBoundary<scalar>> bcs;
    bcs.push_back(fvcc::VolumeBoundary<scalar>(mesh, makeBoundaryDict(type0), 0));
    bcs.push_back(fvcc::VolumeBoundary<scalar>(mesh, makeBoundaryDict(type1), 1));
    fvcc::VolumeField<scalar> phi(exec, "phi", mesh, bcs);
    NeoN::fill(phi.internalVector(), 1.0);
    phi.correctBoundaryConditions();

    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    NeoN::fill(faceFlux.internalVector(), 1.0);
    // the 1D mesh has one face per patch: boundary face 0 is patch 0, boundary face 1 patch 1
    parallelFor(
        faceFlux.boundaryData().value(),
        NEON_LAMBDA(const localIdx bfi) { return bfi == 0 ? flux0 : flux1; }
    );
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    NeoN::fill(gamma.internalVector(), 2.0);
    NeoN::fill(gamma.boundaryData().value(), 2.0);

    // the fused operator needs an upwind-type div scheme
    auto fvSchemes = MAKE_FV_SCHEMES();
    NeoN::Dictionary divSchemes;
    divSchemes.insert(
        "div(faceFlux,phi)", NeoN::TokenList({std::string("Gauss"), std::string("upwind")})
    );
    fvSchemes.insert("divSchemes", divSchemes);
    auto t = scalar(1.0);
    auto dt = scalar(1.0);

    auto unfused = NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi);
    unfused.read(fvSchemes);
    auto fused = NeoN::dsl::optimize(
        NeoN::dsl::imp::div(faceFlux, phi) + NeoN::dsl::imp::laplacian(gamma, phi)
    );
    fused.read(fvSchemes);
    REQUIRE(fused.size() < unfused.size()); // the optimizer fused the two operators

    auto lsU = unfused.template assemble<scalar>(mesh, t, dt);
    auto lsF = fused.template assemble<scalar>(mesh, t, dt);

    INFO(
        "patch types " << type0 << ", " << type1 << "; boundary fluxes " << flux0 << ", " << flux1
                       << "; " << execName
    );
    REQUIRE_THAT(lsF.matrix().values(), Equals(lsU.matrix().values(), Approx {1e-12}));
    REQUIRE_THAT(lsF.rhs(), Equals(lsU.rhs(), Approx {1e-12}));
    REQUIRE_THAT(
        lsF.boundaryMatrix().values(), Equals(lsU.boundaryMatrix().values(), Approx {1e-12})
    );
    REQUIRE_THAT(lsF.boundaryRhs(), Equals(lsU.boundaryRhs(), Approx {1e-12}));
}

} // namespace NeoN
