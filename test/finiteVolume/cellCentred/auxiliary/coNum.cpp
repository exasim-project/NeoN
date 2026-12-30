// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

template<typename T>
using I = std::initializer_list<T>;

TEST_CASE("Courant Number")
{
    namespace fvcc = NeoN::finiteVolume::cellCentred;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    SECTION("can determine maximum courant number of flux field on 1D uniform mesh: " + execName)
    {
        NeoN::UnstructuredMesh mesh = NeoN::create1DUniformMesh(exec, 4);
        std::vector<fvcc::SurfaceBoundary<NeoN::scalar>> bcs {};
        for (auto patchi : I<NeoN::localIdx> {0, 1})
        {
            NeoN::Dictionary dict;
            dict.insert("type", std::string("fixedValue"));
            dict.insert("fixedValue", 1.0);
            bcs.push_back(fvcc::SurfaceBoundary<NeoN::scalar>(mesh, dict, patchi));
        }

        fvcc::SurfaceField<NeoN::scalar> sf(exec, "sf", mesh, bcs);
        NeoN::fill(sf.internalVector(), 1.0);
        sf.correctBoundaryConditions();

        // use arbitrary time step size of 0.01
        const auto [maxCoNum, meanCoNum] = fvcc::computeCoNum(sf, 0.01);

        REQUIRE(maxCoNum == 0.04);
    }
}

TEST_CASE("Courant Number faceBased and cellBased loop strategies agree")
{
    namespace fvcc = NeoN::finiteVolume::cellCentred;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = NeoN::create3DUniformMesh(exec, 4, 3, 2, 1.0, 1.0, 1.0);
    auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(mesh);
    fvcc::SurfaceField<NeoN::scalar> sf(exec, "sf", mesh, bcs);
    Catch::randomizeVector(sf.internalVector());
    Catch::randomizeVector(sf.boundaryData().value());

    const auto [maxFace, meanFace] = fvcc::computeCoNum(sf, 0.01, fvcc::LoopStrategy::faceBased);
    const auto [maxCell, meanCell] = fvcc::computeCoNum(sf, 0.01, fvcc::LoopStrategy::cellBased);
    REQUIRE(RoundOff {}(maxFace, maxCell));
    REQUIRE(RoundOff {}(meanFace, meanCell));
}
