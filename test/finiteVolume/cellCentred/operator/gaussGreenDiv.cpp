// SPDX-FileCopyrightText: 2024 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"


namespace fvcc = NeoN::finiteVolume::cellCentred;

using Operator = NeoN::dsl::Operator;

namespace NeoN
{

TEMPLATE_TEST_CASE("DivOperator", "[template]", NeoN::scalar, NeoN::Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);

    // compute corresponding uniform faceFlux
    // TODO this should be handled outside of the unit test
    fvcc::SurfaceField<scalar> faceFlux(exec, "sf", mesh, surfaceBCs);
    fill(faceFlux.internalVector(), 1.0);
    fill(faceFlux.boundaryData().value(), 1.0);
    // left boundary face (patch 0) has opposite orientation to the flow
    auto bFaceFlux = faceFlux.boundaryData().value().view();
    parallelFor(
        exec, {0, 1}, NEON_LAMBDA(const localIdx i) { bFaceFlux[i] = -1.0; }
    );

    auto volumeBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh);
    fvcc::VolumeField<TestType> phi(exec, "sf", mesh, volumeBCs);
    fill(phi.internalVector(), one<TestType>());
    fill(phi.boundaryData().value(), one<TestType>());
    phi.correctBoundaryConditions();

    auto result = Vector<TestType>(exec, phi.size());
    fill(result, zero<TestType>());

    SECTION("Construct from Token" + execName)
    {
        Input input = TokenList({std::string("Gauss"), std::string("linear")});
        fvcc::DivOperator(Operator::Type::Explicit, faceFlux, phi, input);
    }

    SECTION("Construct from Dictionary" + execName)
    {
        Input input = Dictionary(
            {{std::string("DivOperator"), std::string("Gauss")},
             {std::string("surfaceInterpolation"), std::string("linear")}}
        );
        auto op = fvcc::DivOperator(Operator::Type::Explicit, faceFlux, phi, input);
        op.explicitOperation(result);

        // divergence of a uniform field should be zero
        auto outHost = result.copyToHost();
        auto outHostView = outHost.view();
        for (int i = 0; i < result.size(); i++)
        {
            REQUIRE(outHostView[i] == zero<TestType>());
        }
    }

    SECTION("Implicit operation " + execName)
    {
        if constexpr (std::is_same_v<TestType, scalar>)
        {
            Input input = Dictionary(
                {{std::string("DivOperator"), std::string("Gauss")},
                 {std::string("surfaceInterpolation"), std::string("linear")}}
            );
            auto op = fvcc::DivOperator(Operator::Type::Implicit, faceFlux, phi, input);
            auto ls = la::createEmptyLinearSystem<TestType>(mesh);
            op.implicitOperation(ls);

            // the divergence of a uniform field under a conservative flux is zero,
            // so A*phi - b must vanish for every cell
            auto res = Vector<scalar>(exec, mesh.nCells(), 0.0);
            computeResidual(ls.matrix(), ls.rhs(), phi.internalVector(), res);

            auto resExp = std::vector<NeoN::scalar>(res.size(), 0);
            REQUIRE_THAT(res, Equals(resExp, Approx {1e-12}));
        }
    }
}

TEST_CASE("DivOperator implicit boundary contributions are accumulated")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);

    fvcc::SurfaceField<NeoN::scalar> faceFlux(exec, "sf", mesh, surfaceBCs);
    fill(faceFlux.internalVector(), 1.0);
    fill(faceFlux.boundaryData().value(), 1.0);

    Input input = TokenList({std::string("Gauss"), std::string("linear")});

    SECTION("bRhs accumulates for fixedValue BC on " + execName)
    {
        std::vector<fvcc::VolumeBoundary<NeoN::scalar>> bcs;
        bcs.push_back(fvcc::VolumeBoundary<NeoN::scalar>(
            mesh,
            Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", NeoN::scalar(1.0)}}),
            0
        ));
        bcs.push_back(fvcc::VolumeBoundary<NeoN::scalar>(
            mesh,
            Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", NeoN::scalar(2.0)}}),
            1
        ));
        auto phi = fvcc::VolumeField<NeoN::scalar>(exec, "phi", mesh, bcs);
        fill(phi.internalVector(), NeoN::scalar(1.0));
        phi.correctBoundaryConditions();

        auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar>(mesh);
        dsl::SpatialOperator divOp = dsl::imp::div(faceFlux, phi);
        divOp.read(input);

        divOp.implicitOperation(ls);
        auto bRhsFirst = ls.boundaryRhs().copyToHost();

        // second call without reset: bRhs must accumulate, not overwrite
        divOp.implicitOperation(ls);
        auto bRhsSecond = ls.boundaryRhs().copyToHost();

        auto bRhsFirstV = bRhsFirst.view();
        auto bRhsSecondV = bRhsSecond.view();
        for (localIdx i = 0; i < bRhsFirstV.size(); i++)
        {
            REQUIRE(NeoN::mag(bRhsFirstV[i]) > 0);
            REQUIRE(bRhsSecondV[i] == Catch::Approx(2.0 * bRhsFirstV[i]).margin(1e-8));
        }
    }

    SECTION("bValues has correct sign and accumulates for fixedGradient BC on " + execName)
    {
        std::vector<fvcc::VolumeBoundary<NeoN::scalar>> bcs;
        bcs.push_back(fvcc::VolumeBoundary<NeoN::scalar>(
            mesh,
            Dictionary(
                {{"type", std::string("fixedGradient")}, {"fixedGradient", NeoN::scalar(1.0)}}
            ),
            0
        ));
        bcs.push_back(fvcc::VolumeBoundary<NeoN::scalar>(
            mesh,
            Dictionary(
                {{"type", std::string("fixedGradient")}, {"fixedGradient", NeoN::scalar(1.0)}}
            ),
            1
        ));
        auto phi = fvcc::VolumeField<NeoN::scalar>(exec, "phi", mesh, bcs);
        fill(phi.internalVector(), NeoN::scalar(1.0));
        phi.correctBoundaryConditions();

        auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar>(mesh);
        dsl::SpatialOperator divOp = dsl::imp::div(faceFlux, phi);
        divOp.read(input);

        divOp.implicitOperation(ls);
        auto bValuesFirst = ls.boundaryMatrix().values().copyToHost();
        auto bRhsFirst = ls.boundaryRhs().copyToHost();

        // second call without reset: contributions must accumulate, not overwrite
        divOp.implicitOperation(ls);
        auto bValuesSecond = ls.boundaryMatrix().values().copyToHost();
        auto bRhsSecond = ls.boundaryRhs().copyToHost();

        auto bValuesFirstV = bValuesFirst.view();
        auto bValuesSecondV = bValuesSecond.view();
        auto bRhsFirstV = bRhsFirst.view();
        auto bRhsSecondV = bRhsSecond.view();
        for (localIdx i = 0; i < bValuesFirstV.size(); i++)
        {
            // bValues stores the inverse of the diagonal contribution (bValues -= valueMat)
            // so bValues must be negative when the diagonal contribution is positive
            REQUIRE(bValuesFirstV[i] < 0);
            REQUIRE(bValuesSecondV[i] == Catch::Approx(2.0 * bValuesFirstV[i]).margin(1e-8));
        }
        for (localIdx i = 0; i < bRhsFirstV.size(); i++)
        {
            REQUIRE(bRhsSecondV[i] == Catch::Approx(2.0 * bRhsFirstV[i]).margin(1e-8));
        }
    }
}

TEST_CASE("DivOperator implicit matches explicit for boundary conditions")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // fixedValue, fixedGradient and zeroGradient (a fixedGradient of 0) on each patch
    auto makeBoundaryDict = [](const int type)
    {
        if (type == 0)
        {
            return Dictionary({{"type", std::string("fixedValue")}, {"fixedValue", scalar(0.5)}});
        }
        const scalar gradient = type == 1 ? scalar(3.0) : scalar(0.0);
        return Dictionary({{"type", std::string("fixedGradient")}, {"fixedGradient", gradient}});
    };
    const int type0 = GENERATE(0, 1, 2);
    const int type1 = GENERATE(0, 1, 2);
    // a flux and an operator coefficient other than 1, so a term missing either factor shows up
    const scalar coeff = GENERATE(scalar(1.0), scalar(-2.5));
    const scalar flux = 2.0;

    const localIdx nCells = 10;
    auto mesh = create1DUniformMesh(exec, nCells);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    std::vector<fvcc::VolumeBoundary<scalar>> bcs;
    bcs.push_back(fvcc::VolumeBoundary<scalar>(mesh, makeBoundaryDict(type0), 0));
    bcs.push_back(fvcc::VolumeBoundary<scalar>(mesh, makeBoundaryDict(type1), 1));
    fvcc::VolumeField<scalar> phi(exec, "phi", mesh, bcs);
    // a non-uniform field, so the face values differ from face to face
    auto phiV = phi.internalVector().view();
    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) { phiV[celli] = scalar(1) + scalar(celli * celli) / 10; }
    );
    phi.correctBoundaryConditions();

    // uniform flow in +x: inflow through patch 0, outflow through patch 1
    fvcc::SurfaceField<scalar> faceFlux(exec, "faceFlux", mesh, surfaceBCs);
    fill(faceFlux.internalVector(), flux);
    parallelFor(
        faceFlux.boundaryData().value(),
        NEON_LAMBDA(const localIdx bfi) { return bfi == 0 ? -flux : flux; }
    );

    Input input = TokenList({std::string("Gauss"), std::string("upwind")});

    // implicit: A*phi - b is the sum of the face fluxes F*phi_f of each cell
    auto ls = la::createEmptyLinearSystem<scalar>(mesh);
    dsl::SpatialOperator divImp = coeff * dsl::imp::div(faceFlux, phi);
    divImp.read(input);
    divImp.implicitOperation(ls);
    auto res = Vector<scalar>(exec, nCells, 0.0);
    computeResidual(ls.matrix(), ls.rhs(), phi.internalVector(), res);

    // explicit: the same sum, divided by the cell volume, with phi_f taken from the boundary values
    auto result = Vector<scalar>(exec, nCells, 0.0);
    dsl::SpatialOperator divExp = coeff * dsl::exp::div(faceFlux, phi);
    divExp.read(input);
    divExp.explicitOperation(result);

    auto resHost = res.copyToHost();
    auto resultHost = result.copyToHost();
    auto volHost = mesh.cellVolumes().copyToHost();
    auto [resV, resultV, volV] = views(resHost, resultHost, volHost);

    INFO("patch types " << type0 << ", " << type1 << "; coeff " << coeff << "; " << execName);
    for (localIdx celli = 0; celli < nCells; celli++)
    {
        INFO("cell " << celli);
        REQUIRE(resV[celli] == Catch::Approx(resultV[celli] * volV[celli]).margin(1e-12));
    }
}

// The strategy entry of divSchemes selects faceBased or cellBased accumulation; both
// agree to round-off for the explicit div and the implicit assembly (including the deferred
// correction of linearUpwind), with a flux of both signs and a non-uniform operator coefficient.
TEMPLATE_TEST_CASE(
    "DivOperator faceBased and cellBased loop strategies agree", "[template]", scalar, Vec3
)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const std::string scheme =
        GENERATE(std::string("linear"), std::string("upwind"), std::string("linearUpwind"));
    INFO("executor: " << execName << ", scheme: " << scheme);

    auto mesh = create3DUniformMesh(exec, 4, 3, 2, 1.0, 1.0, 1.0);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);

    fvcc::SurfaceField<scalar> faceFlux(exec, "phi", mesh, surfaceBCs);
    Catch::randomizeVector(faceFlux.internalVector());
    Catch::randomizeVector(faceFlux.boundaryData().value());
    auto fluxV = faceFlux.internalVector().view();
    parallelFor(
        exec, {0, mesh.nInternalFaces()}, NEON_LAMBDA(const localIdx i) { fluxV[i] -= scalar(1.5); }
    );

    auto volumeBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<TestType>>(mesh);
    fvcc::VolumeField<TestType> phi(exec, "U", mesh, volumeBCs);
    Catch::randomizeVector(phi);
    phi.correctBoundaryConditions();

    Vector<scalar> coeffField(exec, mesh.nCells());
    Catch::randomizeVector(coeffField);

    auto makeOp = [&](const std::string& strategy, Operator::Type type)
    {
        Dictionary fvSchemes;
        fvSchemes.insert(
            "divSchemes",
            Dictionary(
                {{"strategy", strategy}, {"div(phi,U)", TokenList({std::string("Gauss"), scheme})}}
            )
        );
        fvcc::DivOperator<TestType> op(type, faceFlux, phi);
        op.read(fvSchemes);
        op.getCoefficient() = dsl::Coeff(coeffField);
        return op;
    };

    Vector<TestType> faceBasedExp(exec, mesh.nCells(), zero<TestType>());
    Vector<TestType> cellBasedExp(exec, mesh.nCells(), zero<TestType>());
    makeOp("faceBased", Operator::Type::Explicit).explicitOperation(faceBasedExp);
    makeOp("cellBased", Operator::Type::Explicit).explicitOperation(cellBasedExp);
    REQUIRE_THAT(cellBasedExp, Equals(faceBasedExp, RoundOff {}));

    auto lsFaceBased = la::createEmptyLinearSystem<TestType>(mesh);
    auto lsCellBased = la::createEmptyLinearSystem<TestType>(mesh);
    makeOp("faceBased", Operator::Type::Implicit).implicitOperation(lsFaceBased);
    makeOp("cellBased", Operator::Type::Implicit).implicitOperation(lsCellBased);
    REQUIRE_THAT(lsCellBased.matrix().values(), Equals(lsFaceBased.matrix().values(), RoundOff {}));
    REQUIRE_THAT(lsCellBased.rhs(), Equals(lsFaceBased.rhs(), RoundOff {}));

    if constexpr (std::is_same_v<TestType, Vec3>)
    {
        // segregated form: scalar matrix, Vec3 rhs
        auto lsFace = la::createEmptyLinearSystem<scalar, Vec3>(mesh);
        auto lsCell = la::createEmptyLinearSystem<scalar, Vec3>(mesh);
        makeOp("faceBased", Operator::Type::Implicit).implicitOperation(lsFace);
        makeOp("cellBased", Operator::Type::Implicit).implicitOperation(lsCell);
        REQUIRE_THAT(lsCell.matrix().values(), Equals(lsFace.matrix().values(), RoundOff {}));
        REQUIRE_THAT(lsCell.rhs(), Equals(lsFace.rhs(), RoundOff {}));
    }
}

} // namespace NeoN
