// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

using NeoN::toLocalIdx;
using NeoN::finiteVolume::cellCentred::SurfaceInterpolation;
using NeoN::finiteVolume::cellCentred::VolumeField;
using NeoN::finiteVolume::cellCentred::SurfaceField;

namespace NeoN
{

template<typename T>
using I = std::initializer_list<T>;

TEMPLATE_TEST_CASE("laplacianOperator fixedValue", "[template]", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 2.0);
    fill(gamma.boundaryData().value(), 2.0);

    auto [boundaryType, firstValue, lastValue] = GENERATE(
        std::tuple<std::string, scalar, scalar> {"fixedValue", 0.5, 10.5},
        std::tuple<std::string, scalar, scalar> {"fixedGradient", -10.0, 10}
    );

    SECTION(boundaryType)
    {
        std::vector<fvcc::VolumeBoundary<TestType>> bcs;
        bcs.push_back(fvcc::VolumeBoundary<TestType>(
            mesh,
            Dictionary(
                {{"type", std::string(boundaryType)}, {boundaryType, firstValue * one<TestType>()}}
            ),
            0
        ));
        bcs.push_back(fvcc::VolumeBoundary<TestType>(
            mesh,
            Dictionary(
                {{"type", std::string(boundaryType)}, {boundaryType, lastValue * one<TestType>()}}
            ),
            1
        ));

        auto phi = fvcc::VolumeField<TestType>(exec, "phi", mesh, bcs);
        parallelFor(
            phi.internalVector(),
            NEON_LAMBDA(const localIdx i) { return scalar(i + 1) * one<TestType>(); }
        );
        phi.correctBoundaryConditions();

        Input input =
            TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});

        SECTION("Construct from Token" + execName)
        {
            fvcc::LaplacianOperator<TestType> lapOp(
                dsl::Operator::Type::Implicit, gamma, phi, input
            );
        }

        SECTION("explicit laplacian operator for constant field on " + execName)
        {
            dsl::SpatialOperator lapOp = dsl::exp::laplacian(gamma, phi);
            lapOp.read(input);
            Vector<TestType> source(exec, nCells, zero<TestType>());
            lapOp.explicitOperation(source);
            auto sourceHost = source.copyToHost();
            auto sourceV = sourceHost.view();
            for (NeoN::localIdx i = 0; i < nCells; i++)
            {
                // the laplacian of a linear function is 0
                REQUIRE(mag(sourceV[i]) == Catch::Approx(0.0).margin(1e-8));
            }
        }

        auto ls = NeoN::la::createEmptyLinearSystem<TestType>(mesh);

        SECTION("implicit laplacian operator of constant field on " + execName)
        {
            dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
            lapOp.read(input);
            // currently only defined for scalar types
            if constexpr (std::is_same_v<TestType, scalar>)
            {
                lapOp.implicitOperation(ls);
                auto res = Vector<scalar>(phi.internalVector());
                fill(res, 1.0);

                computeResidual(ls.matrix(), ls.rhs(), phi.internalVector(), res);

                auto resHost = res.copyToHost();
                auto resV = resHost.view();
                for (localIdx celli = 0; celli < resV.size(); celli++)
                {
                    // the laplacian of a linear function is 0
                    REQUIRE(resV[celli] == Catch::Approx(0.0).margin(1e-8));
                }
            }
        }

        SECTION("implicit laplacian operator scale" + execName)
        {
            if constexpr (std::is_same_v<TestType, scalar>)
            {
                ls.reset();
                dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
                lapOp.read(input);
                lapOp = dsl::Coeff(-0.5) * lapOp;

                lapOp.implicitOperation(ls);

                auto res = Vector<scalar>(phi.internalVector());
                computeResidual(ls.matrix(), ls.rhs(), phi.internalVector(), res);

                auto resHost = res.copyToHost();
                auto resV = resHost.view();
                for (localIdx celli = 0; celli < resV.size(); celli++)
                {
                    // the laplacian of a linear function is 0
                    REQUIRE(resV[celli] == Catch::Approx(0.0).margin(1e-8));
                }
            }
        }
    }
}

// face-varying gamma and phi of "explicit laplacianOperator scales with gamma", usable on host
// and device
NEON_INLINE_FUNCTION scalar gammaTestInternal(const localIdx facei)
{
    return scalar(1.5) + scalar(0.5) * scalar(facei);
}
NEON_INLINE_FUNCTION scalar gammaTestBoundary(const localIdx bfi)
{
    return scalar(3.0) + scalar(2.0) * scalar(bfi);
}
NEON_INLINE_FUNCTION scalar gammaTestPhi(const localIdx celli)
{
    return scalar((celli + 1) * (celli + 1));
}

TEMPLATE_TEST_CASE("explicit laplacianOperator scales with gamma", "[template]", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    auto snGradScheme = GENERATE(std::string("uncorrected"), std::string("corrected"));

    const NeoN::localIdx nCells = 10;
    const scalar cellWidth = 1.0 / scalar(nCells);
    auto mesh = create1DUniformMesh(exec, nCells);

    // A gamma of 1 hides a laplacian that drops gamma, and a uniform gamma hides one that reads
    // gamma at the wrong face, so every internal and boundary face gets its own value.
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    parallelFor(
        gamma.internalVector(),
        NEON_LAMBDA(const localIdx facei) { return gammaTestInternal(facei); }
    );
    parallelFor(
        gamma.boundaryData().value(),
        NEON_LAMBDA(const localIdx bfi) { return gammaTestBoundary(bfi); }
    );

    std::vector<fvcc::VolumeBoundary<TestType>> bcs;
    for (localIdx patchi = 0; patchi < 2; patchi++)
    {
        bcs.push_back(fvcc::VolumeBoundary<TestType>(
            mesh,
            Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", zero<TestType>()}}),
            patchi
        ));
    }

    auto phi = fvcc::VolumeField<TestType>(exec, "phi", mesh, bcs);
    parallelFor(
        phi.internalVector(),
        NEON_LAMBDA(const localIdx i) { return gammaTestPhi(i) * one<TestType>(); }
    );
    phi.correctBoundaryConditions();

    // Reference on the host, face by face: gamma_f |S_f| snGrad_f added to the owner and
    // subtracted from the neighbour, divided by the cell volume. The mesh is orthogonal, so the
    // corrected scheme adds nothing. The fixedValue (0) faces are half a cell from the cell centre.
    std::vector<scalar> expected(static_cast<size_t>(nCells), 0.0);
    {
        auto ownersH = mesh.faceOwners().copyToHost();
        auto neighboursH = mesh.faceNeighbors().copyToHost();
        auto areasH = mesh.faceAreas().copyToHost();
        auto bOwnersH = mesh.boundaryMesh().faceOwners().copyToHost();
        auto bAreasH = mesh.boundaryMesh().faceAreas().copyToHost();
        auto volsH = mesh.cellVolumes().copyToHost();
        const auto [owners, neighbours, areas, bOwners, bAreas, vols] =
            views(ownersH, neighboursH, areasH, bOwnersH, bAreasH, volsH);
        for (localIdx facei = 0; facei < mesh.nInternalFaces(); facei++)
        {
            const auto own = owners[facei];
            const auto nei = neighbours[facei];
            const scalar flux = gammaTestInternal(facei) * areas[facei]
                              * (gammaTestPhi(nei) - gammaTestPhi(own)) / cellWidth;
            expected[static_cast<size_t>(own)] += flux;
            expected[static_cast<size_t>(nei)] -= flux;
        }
        for (localIdx bfi = 0; bfi < mesh.nBoundaryFaces(); bfi++)
        {
            const auto own = bOwners[bfi];
            expected[static_cast<size_t>(own)] +=
                gammaTestBoundary(bfi) * bAreas[bfi] * (0.0 - gammaTestPhi(own)) * 2.0 / cellWidth;
        }
        for (localIdx celli = 0; celli < nCells; celli++)
        {
            expected[static_cast<size_t>(celli)] /= vols[celli];
        }
    }

    SECTION("Gauss linear " + snGradScheme + " on " + execName)
    {
        dsl::SpatialOperator lapOp = dsl::exp::laplacian(gamma, phi);
        lapOp.read(TokenList({std::string("Gauss"), std::string("linear"), snGradScheme}));
        Vector<TestType> source(exec, nCells, zero<TestType>());
        lapOp.explicitOperation(source);

        auto sourceHost = source.copyToHost();
        auto sourceV = sourceHost.view();
        // every cell, including the two next to the fixedValue patches, so the boundary-face
        // gamma is covered as well
        for (localIdx i = 0; i < nCells; i++)
        {
            const scalar e = expected[static_cast<size_t>(i)];
            INFO("cell " << i << ", expected " << e);
            REQUIRE(
                mag(sourceV[i] - e * one<TestType>())
                == Catch::Approx(0.0).margin(1e-10 * std::max(scalar(1), std::abs(e)))
            );
        }
    }
}

TEMPLATE_TEST_CASE("laplacianOperator boundary contributions are accumulated", "[template]", scalar)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const NeoN::localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 1.0);
    fill(gamma.boundaryData().value(), 1.0);

    std::vector<fvcc::VolumeBoundary<TestType>> bcs;
    bcs.push_back(fvcc::VolumeBoundary<TestType>(
        mesh,
        Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", 0.5 * one<TestType>()}}),
        0
    ));
    bcs.push_back(fvcc::VolumeBoundary<TestType>(
        mesh,
        Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", 10.5 * one<TestType>()}}),
        1
    ));

    auto phi = fvcc::VolumeField<TestType>(exec, "phi", mesh, bcs);
    parallelFor(
        phi.internalVector(),
        NEON_LAMBDA(const localIdx i) { return scalar(i + 1) * one<TestType>(); }
    );
    phi.correctBoundaryConditions();

    Input input =
        TokenList({std::string("Gauss"), std::string("linear"), std::string("uncorrected")});

    if constexpr (std::is_same_v<TestType, scalar>)
    {
        SECTION("bValues and bRhs accumulate on repeated calls on " + execName)
        {
            auto ls = la::createEmptyLinearSystem<TestType>(mesh);
            dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
            lapOp.read(input);

            lapOp.implicitOperation(ls);
            auto bValuesFirst = ls.boundaryMatrix().values().copyToHost();
            auto bRhsFirst = ls.boundaryRhs().copyToHost();

            // second call without reset: bValues and bRhs must accumulate, not overwrite
            lapOp.implicitOperation(ls);
            auto bValuesSecond = ls.boundaryMatrix().values().copyToHost();
            auto bRhsSecond = ls.boundaryRhs().copyToHost();

            auto bValuesFirstV = bValuesFirst.view();
            auto bValuesSecondV = bValuesSecond.view();
            auto bRhsFirstV = bRhsFirst.view();
            auto bRhsSecondV = bRhsSecond.view();

            for (localIdx i = 0; i < bValuesFirstV.size(); i++)
            {
                // fixedValue BC: boundary contribution to diagonal is positive (the value
                // subtracted from the diagonal, stored in bValues with matching sign)
                REQUIRE(bValuesFirstV[i] > 0);
                REQUIRE(bValuesSecondV[i] == Catch::Approx(2.0 * bValuesFirstV[i]).margin(1e-8));
            }
            for (localIdx i = 0; i < bRhsFirstV.size(); i++)
            {
                REQUIRE(bRhsFirstV[i] > 0);
                REQUIRE(bRhsSecondV[i] == Catch::Approx(2.0 * bRhsFirstV[i]).margin(1e-8));
            }
        }

        SECTION("removeBoundaryContributions restores interior-only diagonal on " + execName)
        {
            auto ls = la::createEmptyLinearSystem<TestType>(mesh);
            dsl::SpatialOperator lapOp = dsl::imp::laplacian(gamma, phi);
            lapOp.read(input);
            lapOp.implicitOperation(ls);

            auto lsNoBnd = la::removeBoundaryContributions(ls);
            auto diagHost = lsNoBnd.matrix().diag().copyToHost();
            auto diagV = diagHost.view();

            // interior cells have 2 interior face neighbors; boundary cells have 1.
            // after removing boundary contributions, each cell's diagonal reflects only
            // interior face connections — boundary cells should have exactly half the
            // magnitude of interior cells on a uniform 1D mesh.
            for (localIdx i = 1; i < nCells - 1; i++)
            {
                REQUIRE(diagV[i] == Catch::Approx(diagV[1]).margin(1e-8));
            }
            REQUIRE(diagV[0] == Catch::Approx(0.5 * diagV[1]).margin(1e-8));
            REQUIRE(diagV[nCells - 1] == Catch::Approx(0.5 * diagV[1]).margin(1e-8));
        }
    }
}

// The strategy entry of laplacianSchemes selects faceBased or cellBased accumulation; both
// agree to round-off for the explicit Laplacian and the implicit assembly, with a non-uniform
// gamma and operator coefficient.
TEMPLATE_TEST_CASE(
    "LaplacianOperator faceBased and cellBased loop strategies agree", "[template]", scalar, Vec3
)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const std::string snGrad = GENERATE(std::string("uncorrected"), std::string("corrected"));
    INFO("executor: " << execName << ", snGrad: " << snGrad);

    auto mesh = create3DUniformMesh(exec, 4, 3, 2, 1.0, 1.0, 1.0);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    Catch::randomizeVector(gamma.internalVector());
    Catch::randomizeVector(gamma.boundaryData().value());

    auto volumeBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh);
    fvcc::VolumeField<TestType> phi(exec, "phi", mesh, volumeBCs);
    Catch::randomizeVector(phi);
    phi.correctBoundaryConditions();

    Vector<scalar> coeffField(exec, mesh.nCells());
    Catch::randomizeVector(coeffField);

    auto makeOp = [&](const std::string& strategy, dsl::Operator::Type type)
    {
        Dictionary fvSchemes;
        fvSchemes.insert(
            "laplacianSchemes",
            Dictionary(
                {{"strategy", strategy},
                 {"laplacian(gamma,phi)",
                  TokenList({std::string("Gauss"), std::string("linear"), snGrad})}}
            )
        );
        fvcc::LaplacianOperator<TestType> op(type, gamma, phi);
        op.read(fvSchemes);
        op.getCoefficient() = dsl::Coeff(coeffField);
        return op;
    };

    Vector<TestType> faceBasedExp(exec, mesh.nCells(), zero<TestType>());
    Vector<TestType> cellBasedExp(exec, mesh.nCells(), zero<TestType>());
    makeOp("faceBased", dsl::Operator::Type::Explicit).explicitOperation(faceBasedExp);
    makeOp("cellBased", dsl::Operator::Type::Explicit).explicitOperation(cellBasedExp);
    REQUIRE_THAT(cellBasedExp, Equals(faceBasedExp, RoundOff {}));

    auto lsFaceBased = la::createEmptyLinearSystem<TestType>(mesh);
    auto lsCellBased = la::createEmptyLinearSystem<TestType>(mesh);
    makeOp("faceBased", dsl::Operator::Type::Implicit).implicitOperation(lsFaceBased);
    makeOp("cellBased", dsl::Operator::Type::Implicit).implicitOperation(lsCellBased);
    REQUIRE_THAT(lsCellBased.matrix().values(), Equals(lsFaceBased.matrix().values(), RoundOff {}));
    REQUIRE_THAT(lsCellBased.rhs(), Equals(lsFaceBased.rhs(), RoundOff {}));

    if constexpr (std::is_same_v<TestType, Vec3>)
    {
        // segregated form: scalar matrix, Vec3 rhs
        auto lsFace = la::createEmptyLinearSystem<scalar, Vec3>(mesh);
        auto lsCell = la::createEmptyLinearSystem<scalar, Vec3>(mesh);
        makeOp("faceBased", dsl::Operator::Type::Implicit).implicitOperation(lsFace);
        makeOp("cellBased", dsl::Operator::Type::Implicit).implicitOperation(lsCell);
        REQUIRE_THAT(lsCell.matrix().values(), Equals(lsFace.matrix().values(), RoundOff {}));
        REQUIRE_THAT(lsCell.rhs(), Equals(lsFace.rhs(), RoundOff {}));
    }
}

// Implicit slip/symmetry: the scalar-matrix Vec3 Laplacian assembly must populate the linear
// system's per-component diagonal correction (diagCmpt) with γ|S|·coeff·Δ·|n_c|, accumulated per
// cell, rather than touching the shared scalar diagonal. This is the assembly half of the implicit
// transform-BC path (the solver applies it column-by-column).
TEST_CASE("laplacianOperator implicit transform diagCmpt")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    SECTION("implicit slip diagonal correction on " + execName)
    {
        auto mesh = createSingleCellMesh(exec);

        auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
        fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
        const scalar gammaValue = 2.0;
        fill(gamma.internalVector(), gammaValue);
        fill(gamma.boundaryData().value(), gammaValue);

        std::vector<fvcc::VolumeBoundary<Vec3>> bcs;
        for (NeoN::localIdx patchID = 0; patchID < mesh.nBoundaries(); ++patchID)
        {
            bcs.push_back(fvcc::VolumeBoundary<Vec3>(
                mesh, Dictionary({{"type", std::string("slip")}, {"implicit", true}}), patchID
            ));
        }
        auto phi = VolumeField<Vec3>(exec, "phi", mesh, bcs);
        fill(phi.internalVector(), Vec3(1.0, -1.0, 0.5));
        phi.correctBoundaryConditions();

        const scalar coeff = 1.0;
        // GaussGreenLaplacian's constructor consumes interpolation/gradient tokens directly (the
        // DSL strips the leading "Gauss" operator name first), so pass only those two here.
        Input input = TokenList({std::string("linear"), std::string("uncorrected")});
        auto ls = NeoN::la::createEmptyLinearSystem<scalar, Vec3>(mesh);
        fvcc::GaussGreenLaplacian<Vec3, scalar> lapOp(exec, mesh, input);
        lapOp.laplacian(ls, gamma, phi, dsl::Coeff(coeff));

        // the implicit transform path must have lazily allocated diagCmpt, one Vec3 per cell
        REQUIRE(ls.diagCmpt());
        REQUIRE(ls.diagCmpt()->size() == mesh.nCells());

        auto [diagCmptH, nH, magSfH, deltaH, ownerH] = copyToHosts(
            *ls.diagCmpt(),
            mesh.boundaryMesh().faceUnitNormals(),
            mesh.boundaryMesh().faceAreas(),
            mesh.boundaryMesh().deltaCoeffs(),
            mesh.boundaryMesh().faceOwners()
        );

        // expected: per cell, sum over its boundary faces of γ|S|·coeff·Δ·|n_c|
        std::vector<Vec3> expected(mesh.nCells(), Vec3(0.0, 0.0, 0.0));
        for (NeoN::localIdx f = 0; f < toLocalIdx(mesh.nBoundaryFaces()); ++f)
        {
            const auto own = static_cast<sizeType>(ownerH.view()[f]);
            const auto n = nH.view()[f];
            const scalar w = gammaValue * magSfH.view()[f] * coeff * deltaH.view()[f];
            expected[own][0] += w * std::abs(n[0]);
            expected[own][1] += w * std::abs(n[1]);
            expected[own][2] += w * std::abs(n[2]);
        }

        auto diagV = diagCmptH.view();
        for (NeoN::localIdx c = 0; c < toLocalIdx(mesh.nCells()); ++c)
        {
            for (auto d = 0u; d < 3; ++d)
            {
                REQUIRE(diagV[c][d] == Catch::Approx(expected[static_cast<sizeType>(c)][d]));
            }
        }
        // no face on this mesh has a z-normal, so the z-component must be exactly zero
        REQUIRE(diagV[0][2] == Catch::Approx(0.0));
    }
}

} // namespace NeoN
