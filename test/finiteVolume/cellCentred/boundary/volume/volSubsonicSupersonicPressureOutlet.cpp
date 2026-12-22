// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

// Face-flux phi whose boundary faces all carry `flux`; its sign selects inflow/outflow.
fvcc::SurfaceField<NeoN::scalar>
makeFlux(const NeoN::Executor& exec, const NeoN::UnstructuredMesh& mesh, NeoN::scalar flux)
{
    auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
    fvcc::SurfaceField<NeoN::scalar> phi(exec, "phi", mesh, bcs);
    NeoN::fill(phi.internalVector(), flux);
    NeoN::fill(phi.boundaryData().value(), flux);
    return phi;
}

// Volume field whose internal and boundary values all carry `v`.
template<typename ValueType>
fvcc::VolumeField<ValueType> makeVolume(
    const NeoN::Executor& exec,
    const NeoN::UnstructuredMesh& mesh,
    const std::string& name,
    ValueType v
)
{
    auto bcs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<ValueType>>(mesh);
    fvcc::VolumeField<ValueType> f(exec, name, mesh, bcs);
    NeoN::fill(f.internalVector(), v);
    NeoN::fill(f.boundaryData().value(), v);
    return f;
}

TEST_CASE("subsonicSupersonicPressureOutlet_volume")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // c = sqrt(gamma/psi) = sqrt(1.4/1.2) = 1.08.
    // Subsonic (|U| < c): p = p0/(1 + 0.5 psi magSqr(U) (1 - pos(phi))), fixed value.
    // Supersonic (|U| >= c): zero gradient.
    const NeoN::scalar p0 = 2.0;
    const NeoN::scalar psi = 1.2;
    const NeoN::scalar gamma = 1.4;
    const NeoN::scalar internal = 7.0;
    const NeoN::Vec3 slow {0.3, 0.4, 0.0}; // |U| = 0.5, magSqr = 0.25
    const NeoN::Vec3 fast {3.0, 4.0, 0.0}; // |U| = 5

    struct Result
    {
        std::vector<NeoN::scalar> value;
        std::vector<NeoN::scalar> valueFraction;
    };

    auto evaluate = [&](NeoN::Vec3 u, NeoN::scalar flux, bool withContext)
    {
        auto mesh = NeoN::createSingleCellMesh(exec);
        NeoN::Dictionary dict;
        dict.insert("type", std::string("subsonicSupersonicPressureOutlet"));
        dict.insert("p0", p0);
        auto boundary = fvcc::VolumeBoundaryFactory<NeoN::scalar>::create(
            "subsonicSupersonicPressureOutlet", mesh, dict, 0
        );
        REQUIRE(boundary->attributes().fixesValue == false);

        auto field = NeoN::Field<NeoN::scalar>(exec, mesh.nCells(), mesh.boundaryMesh().offset());
        NeoN::fill(field.internalVector(), internal);

        auto phi = makeFlux(exec, mesh, flux);
        auto vel = makeVolume<NeoN::Vec3>(exec, mesh, "U", u);
        auto psiField = makeVolume<NeoN::scalar>(exec, mesh, "psi", psi);
        auto gammaField = makeVolume<NeoN::scalar>(exec, mesh, "gamma", gamma);
        fvcc::BoundaryContext ctx;
        ctx.insert("phi", phi);
        ctx.insert("U", vel);
        ctx.insert("psi", psiField);
        ctx.insert("gamma", gammaField);

        if (withContext) boundary->correctBoundaryCondition(field, ctx);
        else
            boundary->correctBoundaryCondition(field);

        auto [valuesH, valueFractionH] =
            copyToHosts(field.boundaryData().value(), field.boundaryData().valueFraction());
        Result r;
        for (auto& v : valuesH.view(boundary->range()))
            r.value.push_back(v);
        for (auto& f : valueFractionH.view(boundary->range()))
            r.valueFraction.push_back(f);
        return r;
    };

    SECTION("subsonic inflow subtracts the dynamic head " + execName)
    {
        const auto r = evaluate(slow, -1.0, true);
        for (auto v : r.value)
            REQUIRE(v == Catch::Approx(p0 / (1 + 0.5 * psi * 0.25)));
        for (auto f : r.valueFraction)
            REQUIRE(f == Catch::Approx(1.0));
    }

    SECTION("subsonic outflow keeps p0 " + execName)
    {
        const auto r = evaluate(slow, 1.0, true);
        for (auto v : r.value)
            REQUIRE(v == Catch::Approx(p0));
        for (auto f : r.valueFraction)
            REQUIRE(f == Catch::Approx(1.0));
    }

    SECTION("supersonic faces are zero gradient " + execName)
    {
        for (const NeoN::scalar flux : {-1.0, 1.0})
        {
            const auto r = evaluate(fast, flux, true);
            for (auto v : r.value)
                REQUIRE(v == Catch::Approx(internal));
            for (auto f : r.valueFraction)
                REQUIRE(f == Catch::Approx(0.0));
        }
    }

    SECTION("no context degenerates to a fixedValue at p0 " + execName)
    {
        const auto r = evaluate(fast, -1.0, false);
        for (auto v : r.value)
            REQUIRE(v == Catch::Approx(p0));
        for (auto f : r.valueFraction)
            REQUIRE(f == Catch::Approx(1.0));
    }
}
