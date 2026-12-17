// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

using NeoN::toLocalIdx;
using NeoN::finiteVolume::cellCentred::SurfaceField;
using NeoN::finiteVolume::cellCentred::SurfaceInterpolation;
using NeoN::finiteVolume::cellCentred::VolumeField;

namespace NeoN
{

template<typename T>
using I = std::initializer_list<T>;

namespace
{

// Face values of limitedLinear (scalar) or limitedLinearV (Vec3) on a 1D uniform mesh with a
// uniform flux of the given sign and fixed boundary values.
template<typename ValueType>
std::vector<ValueType> interpolate1D(
    const Executor& exec,
    const std::vector<ValueType>& cellValues,
    const ValueType boundaryValue,
    const scalar k,
    const scalar fluxSign
)
{
    auto mesh = create1DUniformMesh(exec, static_cast<localIdx>(cellValues.size()));
    const std::string name =
        std::is_same_v<ValueType, scalar> ? std::string("limitedLinear") : "limitedLinearV";
    auto scheme = SurfaceInterpolation<ValueType>(exec, mesh, TokenList({name, k}));

    std::vector<fvcc::VolumeBoundary<ValueType>> vbcs {};
    std::vector<fvcc::SurfaceBoundary<ValueType>> sbcs {};
    for (auto patchi : I<localIdx> {0, 1})
    {
        Dictionary dict;
        dict.insert("type", std::string("fixedValue"));
        dict.insert("fixedValue", boundaryValue);
        vbcs.push_back(fvcc::VolumeBoundary<ValueType>(mesh, dict, patchi));
        sbcs.push_back(fvcc::SurfaceBoundary<ValueType>(mesh, dict, patchi));
    }

    auto in = VolumeField<ValueType>(exec, "in", mesh, vbcs);
    auto flux = SurfaceField<scalar>(exec, "flux", mesh, {});
    auto out = SurfaceField<ValueType>(exec, "out", mesh, sbcs);

    in.internalVector() = Vector<ValueType>(exec, cellValues);
    in.correctBoundaryConditions();
    fill(flux.internalVector(), fluxSign);

    scheme.interpolate(flux, in, out);
    auto host = out.internalVector().copyToHost();
    return std::vector<ValueType>(host.view().begin(), host.view().end());
}

} // namespace

TEST_CASE("limitedLinearV is registered for vector fields only")
{
    const auto vectorEntries = fvcc::SurfaceInterpolationFactory<Vec3>::entries();
    const auto scalarEntries = fvcc::SurfaceInterpolationFactory<scalar>::entries();

    auto has = [](const auto& entries, const std::string& key)
    { return std::find(entries.begin(), entries.end(), key) != entries.end(); };

    REQUIRE(has(vectorEntries, "limitedLinearV"));
    REQUIRE_FALSE(has(scalarEntries, "limitedLinearV"));
}

// For U = phi * e the direction of the face difference is e everywhere, so the TVD ratio of
// limitedLinearV equals the scalar ratio of phi: each component must equal limitedLinear(phi)*e.
TEST_CASE("limitedLinearV reduces to limitedLinear for a field of fixed direction")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    const scalar k = GENERATE(1.0, 0.5);
    const scalar fluxSign = GENERATE(1.0, -1.0);
    INFO("k = " << k << ", flux sign = " << fluxSign);

    // A step with an overshoot and a smooth part: the limiter takes all values in [0, 1].
    const std::vector<scalar> phi {1.0, 1.0, 1.0, 0.9, 0.3, 0.1, 0.12, 0.2, 0.25, 0.27};
    const Vec3 e(1.0, -2.0, 0.5);

    std::vector<Vec3> u(phi.size());
    std::transform(phi.begin(), phi.end(), u.begin(), [&](scalar v) { return v * e; });

    const auto phiF = interpolate1D<scalar>(exec, phi, 0.5, k, fluxSign);
    const auto uf = interpolate1D<Vec3>(exec, u, 0.5 * e, k, fluxSign);

    REQUIRE(phiF.size() == uf.size());
    for (localIdx i = 0; i < toLocalIdx(phiF.size()); ++i)
    {
        INFO("face " << i);
        for (std::size_t c = 0; c < 3; ++c)
        {
            REQUIRE(uf[i][c] == Catch::Approx(phiF[i] * e[c]).margin(1e-12));
        }
    }
}

// A constant field is reproduced exactly.
TEST_CASE("limitedLinearV preserves a constant vector field")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    const scalar k = GENERATE(0.0, 0.5, 1.0);
    const scalar fluxSign = GENERATE(1.0, -1.0);
    INFO("k = " << k << ", flux sign = " << fluxSign);

    const Vec3 u0(2.0, -1.0, 3.0);
    const std::vector<Vec3> u(8, u0);
    const auto uf = interpolate1D<Vec3>(exec, u, u0, k, fluxSign);

    for (const auto& f : uf)
    {
        for (std::size_t c = 0; c < 3; ++c)
        {
            REQUIRE(f[c] == Catch::Approx(u0[c]).margin(1e-12));
        }
    }
}

TEST_CASE("limitedLinearV limits along the vector face difference")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const scalar k = GENERATE(1.0, 0.5);
    const scalar fluxSign = GENERATE(1.0, -1.0);
    const scalar slope = GENERATE(1.5, 2.0);
    INFO("executor: " << execName << ", k = " << k << ", flux sign = " << fluxSign);
    INFO("directional slope = " << slope);

    // At face 1, dU = (2,1,0) and G_upwind & d = (slope,0,0) for either flux sign.
    // Thus r = 4*slope/5 - 1. The y-component alone would require a zero limiter,
    // whereas the directional limiter is nonzero (and reaches one for slope = 2).
    const std::vector<Vec3> u {
        Vec3(2 - 2 * slope, 1, 0),
        Vec3(0, 0, 0),
        Vec3(2, 1, 0),
        Vec3(2 * slope, 0, 0)
    };
    const auto uf = interpolate1D<Vec3>(exec, u, zero<Vec3>(), k, fluxSign);
    REQUIRE(uf.size() == 3);

    const scalar r = 4 * slope / 5 - 1;
    const scalar limiter = std::min(2 * r / k, scalar(1));
    const Vec3 upwind = fluxSign > 0 ? u[1] : u[2];
    const Vec3 central(1, 0.5, 0);
    const Vec3 expected = limiter * central + (1 - limiter) * upwind;
    for (sizeType c = 0; c < 3; ++c)
    {
        REQUIRE(uf[1][c] == Catch::Approx(expected[c]).margin(1e-12));
    }
}

TEMPLATE_TEST_CASE("limitedLinear schemes accept numeric coefficients", "", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);
    auto mesh = create1DUniformMesh(exec, 4);
    const std::string name = std::is_same_v<TestType, scalar> ? "limitedLinear" : "limitedLinearV";
    const scalar k = GENERATE(0.0, 0.5, 1.0);
    INFO("scheme: " << name << ", k = " << k);

    SECTION("scalar token")
    {
        REQUIRE_NOTHROW(SurfaceInterpolation<TestType>(exec, mesh, TokenList({name, k})));
    }
    SECTION("integer token")
    {
        const label integerK = GENERATE(label(0), label(1));
        REQUIRE_NOTHROW(SurfaceInterpolation<TestType>(exec, mesh, TokenList({name, integerK})));
    }
    SECTION("dictionary")
    {
        Dictionary dict;
        dict.insert("surfaceInterpolation", name);
        dict.insert("limitedLinearCoeff", k);
        REQUIRE_NOTHROW(SurfaceInterpolation<TestType>(exec, mesh, Input(dict)));
    }
}

TEMPLATE_TEST_CASE("limitedLinear schemes reject invalid coefficients", "", scalar, Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);
    auto mesh = create1DUniformMesh(exec, 4);
    const std::string name = std::is_same_v<TestType, scalar> ? "limitedLinear" : "limitedLinearV";
    INFO("scheme: " << name);

    SECTION("missing token")
    {
        REQUIRE_THROWS_AS(
            SurfaceInterpolation<TestType>(exec, mesh, TokenList({name})), NeoNException
        );
    }
    SECTION("nonnumeric token")
    {
        REQUIRE_THROWS_AS(
            SurfaceInterpolation<TestType>(exec, mesh, TokenList({name, std::string("one")})),
            NeoNException
        );
    }
    SECTION("missing dictionary entry")
    {
        Dictionary dict;
        dict.insert("surfaceInterpolation", name);
        REQUIRE_THROWS_AS(SurfaceInterpolation<TestType>(exec, mesh, Input(dict)), NeoNException);
    }
    SECTION("out-of-range or nonfinite coefficient")
    {
        const scalar k = GENERATE(
            scalar(-0.5),
            scalar(2),
            std::numeric_limits<scalar>::infinity(),
            std::numeric_limits<scalar>::quiet_NaN()
        );
        REQUIRE_THROWS_AS(
            SurfaceInterpolation<TestType>(exec, mesh, TokenList({name, k})), NeoNException
        );
        Dictionary dict;
        dict.insert("surfaceInterpolation", name);
        dict.insert("limitedLinearCoeff", k);
        REQUIRE_THROWS_AS(SurfaceInterpolation<TestType>(exec, mesh, Input(dict)), NeoNException);
    }
}

TEST_CASE("limitedLinearV rejects trailing gradient options")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);
    auto mesh = create1DUniformMesh(exec, 4);
    const std::string option = GENERATE(std::string("cellLimited"), std::string("leastSquares"));
    const Input input = TokenList({std::string("limitedLinearV"), scalar(1), option});
    REQUIRE_THROWS_AS(SurfaceInterpolation<Vec3>(exec, mesh, input), NeoNException);
}

} // namespace NeoN
