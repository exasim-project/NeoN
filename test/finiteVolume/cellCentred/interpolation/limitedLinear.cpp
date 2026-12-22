// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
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

namespace
{

// 1D uniform mesh of nCells with a unit flux in the +x direction, so the owner of every internal
// face is the upwind cell. Returns the interpolated face values of the given cell values.
Vector<scalar> interpolateOnRamp(
    const Executor& exec,
    const std::vector<scalar>& cellValues,
    const scalar boundaryValue,
    const Input& input
)
{
    auto mesh = create1DUniformMesh(exec, static_cast<localIdx>(cellValues.size()));
    auto scheme = SurfaceInterpolation<scalar>(exec, mesh, input);

    std::vector<fvcc::VolumeBoundary<scalar>> vbcs {};
    std::vector<fvcc::SurfaceBoundary<scalar>> sbcs {};
    for (auto patchi : I<localIdx> {0, 1})
    {
        Dictionary dict;
        dict.insert("type", std::string("fixedValue"));
        dict.insert("fixedValue", boundaryValue);
        vbcs.push_back(fvcc::VolumeBoundary<scalar>(mesh, dict, patchi));
        sbcs.push_back(fvcc::SurfaceBoundary<scalar>(mesh, dict, patchi));
    }

    auto in = VolumeField<scalar>(exec, "in", mesh, vbcs);
    auto flux = SurfaceField<scalar>(exec, "flux", mesh, {});
    auto out = SurfaceField<scalar>(exec, "out", mesh, sbcs);

    in.internalVector() = Vector<scalar>(exec, cellValues);
    in.correctBoundaryConditions();
    fill(flux.internalVector(), one<scalar>());

    scheme.interpolate(flux, in, out);
    return out.internalVector().copyToHost();
}

Vector<scalar> interpolateOnRamp(
    const Executor& exec,
    const std::vector<scalar>& cellValues,
    const scalar boundaryValue,
    const scalar k,
    const bool cellLimitedGrad = false
)
{
    const TokenList input =
        cellLimitedGrad ? TokenList({std::string("limitedLinear"), k, std::string("cellLimited")})
                        : TokenList({std::string("limitedLinear"), k});
    return interpolateOnRamp(exec, cellValues, boundaryValue, Input(input));
}

} // namespace

// A constant field has a zero face gradient, so the ratio saturates, the limiter is 1 and the
// scheme is pure central differencing — which reproduces the constant exactly.
TEST_CASE("limitedLinear preserves a constant field")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    const std::vector<scalar> cellValues(10, 1.0);
    auto outHost = interpolateOnRamp(exec, cellValues, 1.0, 1.0);

    for (localIdx i = 0; i < toLocalIdx(outHost.size()); i++)
    {
        REQUIRE(outHost.view()[i] == Catch::Approx(1.0).margin(1e-12));
    }
}

// On a smooth (linear) profile the upwind-cell gradient equals the face gradient, so r == 1, the
// limiter is 1 and the scheme must fall back to second-order central differencing: on a uniform
// mesh the face value is the average of the two adjacent cell values. Faces adjacent to a
// boundary cell are excluded — the boundary condition, not the ramp, sets that cell's gradient.
TEST_CASE("limitedLinear is central differencing on a smooth profile")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    std::vector<scalar> cellValues(10);
    for (sizeType i = 0; i < cellValues.size(); i++)
    {
        cellValues[i] = static_cast<scalar>(i);
    }
    auto outHost = interpolateOnRamp(exec, cellValues, 0.0, 1.0);

    for (localIdx i = 1; i < 8; i++)
    {
        const scalar expected =
            0.5 * (cellValues[static_cast<sizeType>(i)] + cellValues[static_cast<sizeType>(i) + 1]);
        REQUIRE(outHost.view()[i] == Catch::Approx(expected).margin(1e-12));
    }
}

// At a local extremum r <= 0, so the limiter collapses to 0 and the scheme is pure upwind. This is
// the boundedness property limitedLinear exists for: the face values either side of a single-cell
// spike must not overshoot it.
TEST_CASE("limitedLinear reduces to upwind at a local extremum")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    std::vector<scalar> cellValues(10, 0.0);
    cellValues[5] = 1.0;
    auto outHost = interpolateOnRamp(exec, cellValues, 0.0, 1.0);

    // Flux is positive, so the owner (lower cell index) is upwind on every face.
    REQUIRE(outHost.view()[4] == Catch::Approx(0.0).margin(1e-12)); // upwind cell 4 -> 0
    REQUIRE(outHost.view()[5] == Catch::Approx(1.0).margin(1e-12)); // upwind cell 5 -> 1

    // No face may exceed the range of the cell values it was built from.
    for (localIdx i = 0; i < toLocalIdx(outHost.size()); i++)
    {
        REQUIRE(outHost.view()[i] >= -1e-12);
        REQUIRE(outHost.view()[i] <= 1.0 + 1e-12);
    }
}

// The limitedLinear coefficient is restricted to [0, 1]; anything else is a spec error and must be
// rejected at construction rather than silently producing an unbounded limiter.
TEST_CASE("limitedLinear rejects an out-of-range coefficient")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create1DUniformMesh(exec, 10);
    Input tooLarge = TokenList({std::string("limitedLinear"), static_cast<scalar>(2.0)});
    REQUIRE_THROWS_AS(SurfaceInterpolation<scalar>(exec, mesh, tooLarge), NeoN::NeoNException);

    Input negative = TokenList({std::string("limitedLinear"), static_cast<scalar>(-0.5)});
    REQUIRE_THROWS_AS(SurfaceInterpolation<scalar>(exec, mesh, negative), NeoN::NeoNException);
}

// The coefficient is part of the scheme spec, not an optional tweak: without it the scheme would
// silently run with a different limiter than the one the case asked for.
TEST_CASE("limitedLinear rejects a missing coefficient")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create1DUniformMesh(exec, 10);
    Input noCoeff = TokenList({std::string("limitedLinear")});
    REQUIRE_THROWS_AS(SurfaceInterpolation<scalar>(exec, mesh, noCoeff), NeoN::NeoNException);

    Input wrongType = TokenList({std::string("limitedLinear"), std::string("one")});
    REQUIRE_THROWS_AS(SurfaceInterpolation<scalar>(exec, mesh, wrongType), NeoN::NeoNException);

    Dictionary emptyDict;
    emptyDict.insert("surfaceInterpolation", std::string("limitedLinear"));
    REQUIRE_THROWS_AS(
        SurfaceInterpolation<scalar>(exec, mesh, Input(emptyDict)), NeoN::NeoNException
    );
}

// The limiter gradient is selectable because it belongs to the transported field rather than to
// this scheme, and a cell-limited one reports a smaller upwind-cell slope than the Gauss-Green
// default. Smaller slope -> smaller TVD ratio -> smaller limiter, so the blend leans further
// towards upwind and can never overshoot what the unlimited gradient produces.
TEST_CASE("limitedLinear cellLimited leans further towards upwind")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    // Monotone increasing, but with a step sharp enough that extrapolating the unlimited gradient
    // from cell 4 undershoots its neighbour minimum -- which is exactly what cellLimited clips.
    const std::vector<scalar> cellValues {0.0, 0.0, 0.0, 0.0, 0.2, 2.0, 2.0, 2.0, 2.0, 2.0};

    auto plain = interpolateOnRamp(exec, cellValues, 0.0, 1.0, false);
    auto limited = interpolateOnRamp(exec, cellValues, 0.0, 1.0, true);

    // Flux is +x, so the owner (lower index) is upwind on every face and central differencing sits
    // above the upwind value on this monotone profile.
    bool differs = false;
    for (localIdx i = 0; i < toLocalIdx(plain.size()); i++)
    {
        REQUIRE(limited.view()[i] <= plain.view()[i] + 1e-12);
        if (limited.view()[i] < plain.view()[i] - 1e-12) differs = true;
    }
    // Guard against a vacuous pass: the flag has to change something on this profile.
    REQUIRE(differs);

    // Face 4 separates cells 4 and 5. The clipped gradient drives the limiter to zero there, so
    // the face takes the upwind cell value outright.
    REQUIRE(limited.view()[4] == Catch::Approx(cellValues[4]).margin(1e-12));
}

// An unrecognised word after the coefficient is a spec error: silently ignoring it would run the
// case with the default gradient while the spec asked for something else.
TEST_CASE("limitedLinear rejects an unknown gradient marker")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create1DUniformMesh(exec, 10);
    Input bogus = TokenList(
        {std::string("limitedLinear"), static_cast<scalar>(1.0), std::string("leastSquares")}
    );
    REQUIRE_THROWS_AS(SurfaceInterpolation<scalar>(exec, mesh, bogus), NeoN::NeoNException);
}

// On phi_i = i^2 the face next to the upwind cell i has the TVD ratio r = (2i - 1)/(2i + 1), so the
// van Leer limiter 2r/(1 + r) is (2i - 1)/(2i). The faces at the boundary cells are excluded, as
// their gradient depends on the boundary value.
TEST_CASE("vanLeer blends with the van Leer limiter")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    std::vector<scalar> cellValues(10);
    for (sizeType i = 0; i < cellValues.size(); i++)
    {
        cellValues[i] = static_cast<scalar>(i * i);
    }
    auto outHost =
        interpolateOnRamp(exec, cellValues, 0.0, Input(TokenList({std::string("vanLeer")})));

    for (localIdx i = 1; i < 8; i++)
    {
        const scalar c = static_cast<scalar>(i);
        const scalar limiter = (2 * c - 1) / (2 * c);
        const scalar expected = c * c + limiter * 0.5 * (2 * c + 1);
        REQUIRE(outHost.view()[i] == Catch::Approx(expected).margin(1e-12));
    }
}

TEST_CASE("vanLeer reduces to upwind at a local extremum")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    std::vector<scalar> cellValues(10, 0.0);
    cellValues[5] = 1.0;
    auto outHost =
        interpolateOnRamp(exec, cellValues, 0.0, Input(TokenList({std::string("vanLeer")})));

    REQUIRE(outHost.view()[4] == Catch::Approx(0.0).margin(1e-12)); // upwind cell 4 -> 0
    REQUIRE(outHost.view()[5] == Catch::Approx(1.0).margin(1e-12)); // upwind cell 5 -> 1
}

} // namespace NeoN
