// SPDX-FileCopyrightText: 2026 NeoN authors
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

// The fused ddt + div + laplacian must assemble the system of the un-fused BDF1 ddt, upwind div and
// laplacian, boundary terms included, for every boundary type and both flow directions on each
// patch, with either mesh iteration.
TEMPLATE_TEST_CASE("DdtDivLaplacian fused matches unfused ddt + div - laplacian", "", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // fixedValue, fixedGradient and zeroGradient (a fixedGradient of 0) on each patch
    auto makeBoundaryDict = [](const int type)
    {
        if (type == 0)
        {
            return Dictionary(
                {{"type", std::string("fixedValue")},
                 {"fixedValue", TestType(0.5 * one<TestType>())}}
            );
        }
        const auto gradient = type == 1 ? one<TestType>() : zero<TestType>();
        return Dictionary({{"type", std::string("fixedGradient")}, {"fixedGradient", gradient}});
    };
    const int type0 = GENERATE(0, 1, 2);
    const int type1 = GENERATE(0, 1, 2);
    // outward boundary flux on each patch: positive is outflow, negative is inflow
    const scalar flux0 = GENERATE(scalar(1.0), scalar(-1.0));
    const scalar flux1 = GENERATE(scalar(1.0), scalar(-1.0));
    const bool cellBased = GENERATE(false, true);

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    std::vector<fvcc::VolumeBoundary<TestType>> bcs;
    bcs.push_back(fvcc::VolumeBoundary<TestType>(mesh, makeBoundaryDict(type0), 0));
    bcs.push_back(fvcc::VolumeBoundary<TestType>(mesh, makeBoundaryDict(type1), 1));
    fvcc::VolumeField<TestType> u(exec, "u", mesh, bcs);
    parallelFor(
        u.internalVector(),
        NEON_LAMBDA(const localIdx celli) { return (1.0 + 0.1 * celli) * one<TestType>(); }
    );
    u.correctBoundaryConditions();

    Database db;
    auto& fields = fvcc::VectorCollection::instance(db, "fields");
    auto& uReg = fields.registerVector<fvcc::VolumeField<TestType>>(
        fvcc::CreateFromExistingVector<fvcc::VolumeField<TestType>> {
            .name = "u", .field = u, .timeIndex = 1, .iterationIndex = 0, .subCycleIndex = 0
        }
    );
    parallelFor(
        oldTime(uReg).internalVector(),
        NEON_LAMBDA(const localIdx celli) { return (2.0 - 0.3 * celli) * one<TestType>(); }
    );

    fvcc::SurfaceField<scalar> faceFlux(exec, "phi", mesh, surfaceBCs);
    fill(faceFlux.internalVector(), 1.0);
    // the 1D mesh has one face per patch: boundary face 0 is patch 0, boundary face 1 patch 1
    parallelFor(
        faceFlux.boundaryData().value(),
        NEON_LAMBDA(const localIdx bfi) { return bfi == 0 ? flux0 : flux1; }
    );
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 2.0);
    fill(gamma.boundaryData().value(), 2.0);

    const Dictionary fvSchemes {
        {"ddtSchemes", Dictionary {{"ddt(u)", std::string("BDF1")}}},
        {"divSchemes",
         Dictionary {{"div(phi,u)", TokenList({std::string("Gauss"), std::string("upwind")})}}},
        {"laplacianSchemes",
         Dictionary {
             {"laplacian(gamma,u)",
              TokenList({std::string("Gauss"), std::string("linear"), std::string("corrected")})}
         }}
    };
    const scalar dt = 0.25;

    auto ddtOp = dsl::imp::ddt(uReg);
    dsl::SpatialOperator<TestType> divOp = dsl::imp::div(faceFlux, uReg);
    dsl::SpatialOperator<TestType> lapOp = -1.0 * dsl::imp::laplacian(gamma, uReg);
    ddtOp.read(fvSchemes);
    divOp.read(fvSchemes);
    lapOp.read(fvSchemes);
    dsl::TemporalOperator<TestType> fusedOp =
        fvcc::GaussGreenDdtDivLaplacian<TestType>(exec, divOp.getConfig(), lapOp.getConfig());
    fusedOp.read(fvSchemes);

    auto emptySystem = [&]()
    {
        std::shared_ptr<la::MeshIterationStrategy> strategy =
            cellBased ? std::shared_ptr<la::MeshIterationStrategy>(
                std::make_shared<la::CellBasedIterator>()
            )
                      : std::make_shared<la::FaceBasedIterator>();
        return la::createEmptyLinearSystem<TestType>(mesh, strategy);
    };
    auto lsU = emptySystem();
    ddtOp.implicitOperation(lsU, 0.0, dt);
    divOp.implicitOperation(lsU);
    lapOp.implicitOperation(lsU);
    auto lsF = emptySystem();
    fusedOp.implicitOperation(lsF, 0.0, dt);

    INFO(
        "patch types " << type0 << ", " << type1 << "; boundary fluxes " << flux0 << ", " << flux1
                       << (cellBased ? "; cell based; " : "; face based; ") << execName
    );
    REQUIRE_THAT(lsF.matrix().values(), Equals(lsU.matrix().values(), Approx {1e-12}));
    REQUIRE_THAT(lsF.rhs(), Equals(lsU.rhs(), Approx {1e-12}));
    REQUIRE_THAT(
        lsF.boundaryMatrix().values(), Equals(lsU.boundaryMatrix().values(), Approx {1e-12})
    );
    REQUIRE_THAT(lsF.boundaryRhs(), Equals(lsU.boundaryRhs(), Approx {1e-12}));
}

// The kernels assemble the upwind div only, so read() refuses every other div scheme instead of
// assembling upwind under its name.
TEST_CASE("DdtDivLaplacian refuses div schemes other than Gauss upwind")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const auto divScheme = GENERATE(
        TokenList({std::string("Gauss"), std::string("linear")}),
        TokenList({std::string("Gauss"), std::string("linearUpwind"), std::string("grad(u)")}),
        TokenList({std::string("Gauss"), std::string("limitedLinear"), scalar(1)}),
        TokenList({std::string("bounded"), std::string("Gauss"), std::string("upwind")})
    );

    auto mesh = create1DUniformMesh(exec, 10);
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::VolumeField<scalar> u(
        exec, "u", mesh, fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh)
    );
    fvcc::SurfaceField<scalar> faceFlux(exec, "phi", mesh, surfaceBCs);
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    const TokenList lapScheme({std::string("Gauss"), std::string("linear"), std::string("corrected")}
    );
    const Dictionary upwind {
        {"divSchemes",
         Dictionary {{"div(phi,u)", TokenList({std::string("Gauss"), std::string("upwind")})}}},
        {"laplacianSchemes", Dictionary {{"laplacian(gamma,u)", lapScheme}}}
    };
    const Dictionary other {
        {"divSchemes", Dictionary {{"div(phi,u)", divScheme}}},
        {"laplacianSchemes", Dictionary {{"laplacian(gamma,u)", lapScheme}}}
    };
    dsl::SpatialOperator<scalar> divOp = dsl::imp::div(faceFlux, u);
    dsl::SpatialOperator<scalar> lapOp = dsl::imp::laplacian(gamma, u);
    fvcc::GaussGreenDdtDivLaplacian<scalar> fusedOp(exec, divOp.getConfig(), lapOp.getConfig());

    INFO("div scheme " << divScheme.get<std::string>(1) << " on " << execName);
    REQUIRE_NOTHROW(fusedOp.read(upwind));
    REQUIRE_THROWS_AS(fusedOp.read(other), NeoN::NeoNException);
}

} // namespace NeoN
