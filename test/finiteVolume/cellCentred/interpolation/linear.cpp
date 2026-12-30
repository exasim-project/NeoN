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

TEMPLATE_TEST_CASE("linear", "", NeoN::scalar, NeoN::Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto mesh = create1DUniformMesh(exec, 10);
    Input input = TokenList({std::string("linear")});
    auto linear = SurfaceInterpolation<TestType>(exec, mesh, input);
    std::vector<fvcc::VolumeBoundary<TestType>> vbcs {};
    std::vector<fvcc::SurfaceBoundary<TestType>> sbcs {};
    for (auto patchi : I<NeoN::localIdx> {0, 1})
    {
        Dictionary dict;
        dict.insert("type", std::string("fixedValue"));
        dict.insert("fixedValue", one<TestType>());
        sbcs.push_back(fvcc::SurfaceBoundary<TestType>(mesh, dict, patchi));
        vbcs.push_back(fvcc::VolumeBoundary<TestType>(mesh, dict, patchi));
    }

    auto in = VolumeField<TestType>(exec, "in", mesh, vbcs);
    auto out = SurfaceField<TestType>(exec, "out", mesh, sbcs);

    fill(in.internalVector(), one<TestType>());
    in.correctBoundaryConditions();

    linear.interpolate(in, out);
    out.correctBoundaryConditions();

    auto outHost = out.internalVector().copyToHost();
    const auto nInternal = toLocalIdx(mesh.nInternalFaces());
    for (NeoN::localIdx i = 0; i < nInternal; i++)
    {
        REQUIRE(outHost.view()[i] == one<TestType>());
    }

    // boundary face values are now in boundaryData().value()
    auto outBHost = out.boundaryData().value().copyToHost();
    for (NeoN::localIdx i = 0; i < mesh.nBoundaryFaces(); i++)
    {
        REQUIRE(outBHost.view()[i] == one<TestType>());
    }
}

// w*P + (1 - w)*N rounds away from P == N for some weights; w*(P - N) + N cannot.
TEMPLATE_TEST_CASE("linear returns equal cell values exactly", "", NeoN::scalar, NeoN::Vec3)
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create1DUniformMesh(exec, 100);
    auto weights = SurfaceField<scalar>(exec, "weights", mesh, {});
    auto w = weights.internalVector().view();
    parallelFor(
        exec,
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx facei) { w[facei] = scalar(facei + 1) / scalar(100); }
    );
    const TestType value = scalar(0.1) * one<TestType>();
    auto in = VolumeField<TestType>(exec, "in", mesh, {});
    auto out = SurfaceField<TestType>(exec, "out", mesh, {});
    fill(in.internalVector(), value);

    fvcc::computeLinearInterpolation(in, weights, out);

    auto outHost = out.internalVector().copyToHost();
    for (localIdx i = 0; i < mesh.nInternalFaces(); i++)
    {
        REQUIRE(outHost.view()[i] == value);
    }
}
}
