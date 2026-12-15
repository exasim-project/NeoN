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

TEST_CASE("totalTemperature_volume")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // T = T0/(1 + 0.5 psi (gamma - 1)/gamma (1 - pos0(phi)) magSqr(U)):
    // T0 on outflow, reduced by the dynamic temperature on inflow.
    const NeoN::scalar T0 = 300.0;
    const NeoN::scalar gamma = 1.4;
    const NeoN::scalar psi = 1.2;
    const NeoN::Vec3 u {3.0, 4.0, 0.0}; // magSqr = 25
    const NeoN::scalar gM1ByG = (gamma - 1) / gamma;

    auto makeBoundary = [&](const NeoN::UnstructuredMesh& mesh)
    {
        NeoN::Dictionary dict;
        dict.insert("type", std::string("totalTemperature"));
        dict.insert("T0", T0);
        dict.insert("gamma", gamma);
        return fvcc::VolumeBoundaryFactory<NeoN::scalar>::create("totalTemperature", mesh, dict, 0);
    };

    // Boundary values after correcting with the given flux; psi in the context if withPsi.
    auto evaluate = [&](NeoN::scalar flux, bool withPsi)
    {
        auto mesh = NeoN::createSingleCellMesh(exec);
        auto boundary = makeBoundary(mesh);
        REQUIRE(boundary->attributes().fixesValue == true);

        auto field = NeoN::Field<NeoN::scalar>(exec, mesh.nCells(), mesh.boundaryMesh().offset());
        NeoN::fill(field.internalVector(), 1.0);

        auto phi = makeFlux(exec, mesh, flux);
        auto vel = makeVolume<NeoN::Vec3>(exec, mesh, "U", u);
        auto psiField = makeVolume<NeoN::scalar>(exec, mesh, "psi", psi);
        fvcc::BoundaryContext ctx;
        ctx.insert("phi", phi);
        ctx.insert("U", vel);
        if (withPsi) ctx.insert("psi", psiField);

        boundary->correctBoundaryCondition(field, ctx);

        auto [valuesH, valueFractionH] =
            copyToHosts(field.boundaryData().value(), field.boundaryData().valueFraction());
        std::vector<NeoN::scalar> values;
        for (auto& v : valuesH.view(boundary->range()))
            values.push_back(v);
        for (auto& f : valueFractionH.view(boundary->range()))
            REQUIRE(f == Catch::Approx(1.0));
        return values;
    };

    SECTION("inflow subtracts the dynamic temperature " + execName)
    {
        for (auto v : evaluate(-2.0, true))
            REQUIRE(v == Catch::Approx(T0 / (1 + 0.5 * psi * gM1ByG * 25.0)));
    }

    SECTION("outflow keeps T0 " + execName)
    {
        for (auto v : evaluate(2.0, true))
            REQUIRE(v == Catch::Approx(T0));
    }

    SECTION("psi missing from the context gives T0 " + execName)
    {
        for (auto v : evaluate(-2.0, false))
            REQUIRE(v == Catch::Approx(T0));
    }

    SECTION("no context degenerates to a fixedValue at T0 " + execName)
    {
        auto mesh = NeoN::createSingleCellMesh(exec);
        auto boundary = makeBoundary(mesh);

        auto field = NeoN::Field<NeoN::scalar>(exec, mesh.nCells(), mesh.boundaryMesh().offset());
        NeoN::fill(field.internalVector(), 1.0);
        boundary->correctBoundaryCondition(field);

        auto valuesH = copyToHosts(field.boundaryData().value());
        for (auto& v : std::get<0>(valuesH).view(boundary->range()))
            REQUIRE(v == Catch::Approx(T0));
    }

    SECTION("omitting T0 or gamma is rejected " + execName)
    {
        auto mesh = NeoN::createSingleCellMesh(exec);

        NeoN::Dictionary noT0;
        noT0.insert("type", std::string("totalTemperature"));
        noT0.insert("gamma", gamma);
        REQUIRE_THROWS(
            fvcc::VolumeBoundaryFactory<NeoN::scalar>::create("totalTemperature", mesh, noT0, 0)
        );

        NeoN::Dictionary noGamma;
        noGamma.insert("type", std::string("totalTemperature"));
        noGamma.insert("T0", T0);
        REQUIRE_THROWS(
            fvcc::VolumeBoundaryFactory<NeoN::scalar>::create("totalTemperature", mesh, noGamma, 0)
        );
    }
}
