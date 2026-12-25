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

namespace
{

/* @brief boundary condition of one patch and the flux out of it: positive is outflow */
struct PatchCase
{
    std::string type;
    scalar value; // of the entry named as the type
    scalar flux;
};

const std::vector<PatchCase> PATCH_CASES {
    {"fixedValue", 0.5, 1.0},
    {"fixedValue", 0.5, -1.0},
    {"fixedGradient", 1.0, 1.0},
    {"fixedGradient", 1.0, -1.0},
    {"fixedGradient", 0.0, 1.0}, // zeroGradient
    {"fixedGradient", 0.0, -1.0}
};

template<typename ValueType>
void requireSameSystem(
    const la::LinearSystem<ValueType>& actual, const la::LinearSystem<ValueType>& expected
)
{
    REQUIRE_THAT(actual.matrix().values(), Equals(expected.matrix().values(), Approx {1e-12}));
    REQUIRE_THAT(actual.rhs(), Equals(expected.rhs(), Approx {1e-12}));
    REQUIRE_THAT(
        actual.boundaryMatrix().values(), Equals(expected.boundaryMatrix().values(), Approx {1e-12})
    );
    REQUIRE_THAT(actual.boundaryRhs(), Equals(expected.boundaryRhs(), Approx {1e-12}));
}

}

// The fused operators must assemble the system of the un-fused ones, boundary terms included, for
// every boundary type and both flow directions on each patch.
TEMPLATE_TEST_CASE("Fused operators match unfused on every boundary", "", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const auto patch0 = GENERATE(from_range(PATCH_CASES));
    const auto patch1 = GENERATE(from_range(PATCH_CASES));
    const bool cellBased = GENERATE(false, true);
    INFO(
        "patch 0 " << patch0.type << " " << patch0.value << " flux " << patch0.flux << "; patch 1 "
                   << patch1.type << " " << patch1.value << " flux " << patch1.flux
                   << (cellBased ? "; cell based; " : "; face based; ") << execName
    );

    auto mesh = create1DUniformMesh(exec, 10);
    auto boundary = [&](const PatchCase& patch, localIdx patchID)
    {
        const TestType value = patch.value * one<TestType>();
        return fvcc::VolumeBoundary<TestType>(
            mesh, Dictionary({{"type", patch.type}, {patch.type, value}}), patchID
        );
    };
    const std::vector<fvcc::VolumeBoundary<TestType>> bcs {
        boundary(patch0, 0), boundary(patch1, 1)
    };
    fvcc::VolumeField<TestType> u(exec, "u", mesh, bcs);

    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    fvcc::SurfaceField<scalar> faceFlux(exec, "phi", mesh, surfaceBCs);
    fill(faceFlux.internalVector(), 1.0);
    // the 1D mesh has one face per patch
    faceFlux.boundaryData().value() = Vector<scalar>(exec, {patch0.flux, patch1.flux});
    fvcc::SurfaceField<scalar> gamma(exec, "gamma", mesh, surfaceBCs);
    fill(gamma.internalVector(), 2.0);
    fill(gamma.boundaryData().value(), 2.0);

    auto schemes = [](const std::string& snGrad)
    {
        return Dictionary {
            {"ddtSchemes", Dictionary {{"ddt(u)", std::string("BDF1")}}},
            {"divSchemes",
             Dictionary {{"div(phi,u)", TokenList({std::string("Gauss"), std::string("upwind")})}}},
            {"laplacianSchemes",
             Dictionary {
                 {"laplacian(gamma,u)",
                  TokenList({std::string("Gauss"), std::string("linear"), snGrad})}
             }}
        };
    };
    auto emptySystem = [&]()
    {
        std::shared_ptr<la::MeshIterationStrategy> strategy =
            cellBased ? std::shared_ptr<la::MeshIterationStrategy>(
                std::make_shared<la::CellBasedIterator>()
            )
                      : std::make_shared<la::FaceBasedIterator>();
        return la::createEmptyLinearSystem<TestType>(mesh, strategy);
    };
    const scalar dt = 0.25;

    SECTION("div + laplacian from the optimizer")
    {
        fill(u.internalVector(), one<TestType>());
        u.correctBoundaryConditions();

        auto unfused = dsl::imp::div(faceFlux, u) + dsl::imp::laplacian(gamma, u);
        auto fused = dsl::optimize(unfused);
        REQUIRE(fused.size() < unfused.size()); // the optimizer fused the two operators
        unfused.read(schemes("uncorrected"));
        fused.read(schemes("uncorrected"));

        auto lsU = emptySystem();
        unfused.assemble(0.0, dt, lsU, mesh);
        auto lsF = emptySystem();
        fused.assemble(0.0, dt, lsF, mesh);

        requireSameSystem(lsF, lsU);
    }

    // multipliers that vary between the cells: each row takes those of its own cell
    SECTION("ddt + div - laplacian")
    {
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
        Vector<scalar> divCoeff(exec, mesh.nCells());
        parallelFor(
            divCoeff, NEON_LAMBDA(const localIdx celli) { return 2.0 + 0.5 * celli; }
        );
        Vector<scalar> lapCoeff(exec, mesh.nCells());
        parallelFor(
            lapCoeff, NEON_LAMBDA(const localIdx celli) { return 0.2 * celli - 3.0; }
        );

        auto ddtOp = dsl::imp::ddt(uReg);
        dsl::SpatialOperator<TestType> divOp = divCoeff * dsl::imp::div(faceFlux, uReg);
        dsl::SpatialOperator<TestType> lapOp = lapCoeff * dsl::imp::laplacian(gamma, uReg);
        const auto fvSchemes = schemes("corrected");
        ddtOp.read(fvSchemes);
        divOp.read(fvSchemes);
        lapOp.read(fvSchemes);
        dsl::TemporalOperator<TestType> fusedOp =
            fvcc::GaussGreenDdtDivLaplacian<TestType>(exec, divOp.getConfig(), lapOp.getConfig());
        fusedOp.read(fvSchemes);

        auto lsU = emptySystem();
        ddtOp.implicitOperation(lsU, 0.0, dt);
        divOp.implicitOperation(lsU);
        lapOp.implicitOperation(lsU);
        auto lsF = emptySystem();
        fusedOp.implicitOperation(lsF, 0.0, dt);

        requireSameSystem(lsF, lsU);
    }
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
    const TokenList lapScheme(
        {std::string("Gauss"), std::string("linear"), std::string("corrected")}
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
