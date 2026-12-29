// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

#include <cmath>

#include "boundaryTestFields.hpp"

TEST_CASE("subsonicSupersonicPressureOutlet_volume")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // c^2 = gamma/psi = 1.25/0.3125 = 4 exactly, so |U| = c = 2 is representable.
    // Subsonic: p0 on outflow, p0/(1 + 0.5 psi (gamma - 1)/gamma |U|^2)^(gamma/(gamma - 1)) on
    // inflow, fixed value. Supersonic (|U| >= c): zero gradient.
    const NeoN::scalar p0 = 2.0;
    const NeoN::scalar psi = 0.3125;
    const NeoN::scalar gamma = 1.25;
    const NeoN::scalar internal = 7.0;
    const NeoN::Vec3 slow {0.6, 0.8, 0.0}; // |U| = 1
    const NeoN::Vec3 sonic {2.0, 0.0, 0.0};
    const NeoN::Vec3 fast {3.0, 4.0, 0.0}; // |U| = 5
    const NeoN::scalar inflowP =
        p0 / std::pow(1 + 0.5 * psi * (gamma - 1) / gamma * 1.0, gamma / (gamma - 1));

    auto mesh = NeoN::createSingleCellMesh(exec); // four patches of one face each
    const auto nPatches = NeoN::localIdx(mesh.boundaryMesh().offset().size() - 1);

    auto makeDict = [&]()
    {
        NeoN::Dictionary dict;
        dict.insert("type", std::string("subsonicSupersonicPressureOutlet"));
        dict.insert("p0", p0);
        dict.insert("gamma", gamma);
        return dict;
    };
    auto makeField = [&]()
    {
        auto field = NeoN::Field<NeoN::scalar>(exec, mesh.nCells(), mesh.boundaryMesh().offset());
        NeoN::fill(field.internalVector(), internal);
        return field;
    };
    // corrects every patch, returns value and valueFraction of every boundary face
    auto correctAll =
        [&](NeoN::Field<NeoN::scalar>& field, const NeoN::Dictionary& dict, auto&& correct)
    {
        for (NeoN::localIdx patch = 0; patch < nPatches; ++patch)
        {
            auto boundary = fvcc::VolumeBoundaryFactory<NeoN::scalar>::create(
                "subsonicSupersonicPressureOutlet", mesh, dict, patch
            );
            REQUIRE(boundary->attributes().fixesValue == false);
            correct(*boundary, field);
        }
        auto [valueH, fractionH] =
            copyToHosts(field.boundaryData().value(), field.boundaryData().valueFraction());
        std::vector<NeoN::scalar> value, fraction;
        for (auto v : valueH.view())
            value.push_back(v);
        for (auto f : fractionH.view())
            fraction.push_back(f);
        return std::pair {value, fraction};
    };

    // u: velocity per boundary face
    auto evaluate = [&](std::vector<NeoN::Vec3> u, NeoN::scalar flux)
    {
        auto phi = makeFlux(exec, mesh, flux);
        auto vel = makeVolume<NeoN::Vec3>(exec, mesh, "U", NeoN::Vec3 {});
        vel.boundaryData().value() = NeoN::Vector<NeoN::Vec3>(exec, u);
        auto psiField = makeVolume<NeoN::scalar>(exec, mesh, "psi", psi);
        fvcc::BoundaryContext ctx;
        ctx.insert("phi", phi);
        ctx.insert("U", vel);
        ctx.insert("psi", psiField);
        auto field = makeField();
        return correctAll(
            field, makeDict(), [&](auto& bc, auto& f) { bc.correctBoundaryCondition(f, ctx); }
        );
    };

    SECTION("subsonic inflow imposes the isentropic static pressure " + execName)
    {
        const auto [value, fraction] = evaluate({slow, slow, slow, slow}, -1.0);
        for (auto v : value)
            REQUIRE(v == Catch::Approx(inflowP));
        for (auto f : fraction)
            REQUIRE(f == 1.0);
    }

    SECTION("subsonic outflow keeps p0 " + execName)
    {
        const auto [value, fraction] = evaluate({slow, slow, slow, slow}, 1.0);
        for (auto v : value)
            REQUIRE(v == p0);
        for (auto f : fraction)
            REQUIRE(f == 1.0);
    }

    SECTION("sonic and supersonic faces are zero gradient " + execName)
    {
        for (const NeoN::scalar flux : {-1.0, 1.0})
        {
            const auto [value, fraction] = evaluate({sonic, fast, sonic, fast}, flux);
            for (auto v : value)
                REQUIRE(v == internal);
            for (auto f : fraction)
                REQUIRE(f == 0.0);
        }
    }

    SECTION("subsonic and supersonic faces side by side " + execName)
    {
        const auto [value, fraction] = evaluate({slow, fast, slow, sonic}, -1.0);
        REQUIRE(value[0] == Catch::Approx(inflowP));
        REQUIRE(value[1] == internal);
        REQUIRE(value[2] == Catch::Approx(inflowP));
        REQUIRE(value[3] == internal);
        REQUIRE(fraction == std::vector<NeoN::scalar> {1.0, 0.0, 1.0, 0.0});
    }

    SECTION("field names from the dictionary " + execName)
    {
        auto dict = makeDict();
        dict.insert("phi", std::string("flux"));
        dict.insert("U", std::string("velocity"));
        dict.insert("psi", std::string("thermo:psi"));
        auto phi = makeFlux(exec, mesh, -1.0);
        auto vel = makeVolume<NeoN::Vec3>(exec, mesh, "velocity", slow);
        auto psiField = makeVolume<NeoN::scalar>(exec, mesh, "thermo:psi", psi);
        fvcc::BoundaryContext ctx;
        ctx.insert("flux", phi);
        ctx.insert("velocity", vel);
        ctx.insert("thermo:psi", psiField);
        auto field = makeField();
        const auto [value, fraction] = correctAll(
            field, dict, [&](auto& bc, auto& f) { bc.correctBoundaryCondition(f, ctx); }
        );
        for (auto v : value)
            REQUIRE(v == Catch::Approx(inflowP));
    }

    SECTION("a context without psi is an error " + execName)
    {
        auto phi = makeFlux(exec, mesh, -1.0);
        auto vel = makeVolume<NeoN::Vec3>(exec, mesh, "U", slow);
        fvcc::BoundaryContext ctx;
        ctx.insert("phi", phi);
        ctx.insert("U", vel);
        auto boundary = fvcc::VolumeBoundaryFactory<NeoN::scalar>::create(
            "subsonicSupersonicPressureOutlet", mesh, makeDict(), 0
        );
        auto field = makeField();
        REQUIRE_THROWS_AS(boundary->correctBoundaryCondition(field, ctx), NeoN::NeoNException);
    }

    SECTION("no context is a fixedValue at p0 " + execName)
    {
        auto field = makeField();
        const auto [value, fraction] = correctAll(
            field, makeDict(), [](auto& bc, auto& f) { bc.correctBoundaryCondition(f); }
        );
        for (auto v : value)
            REQUIRE(v == p0);
        for (auto f : fraction)
            REQUIRE(f == 1.0);
    }
}
