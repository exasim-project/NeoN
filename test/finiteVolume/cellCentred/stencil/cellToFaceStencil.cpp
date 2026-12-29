// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoN
{

TEST_CASE("CellToFaceStencil lists internal, then boundary faces in ascending order")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO("executor: " << execName);

    auto mesh = create3DUniformMesh(exec, 4, 3, 2);
    const auto own = mesh.faceOwners().copyToHost();
    const auto nei = mesh.faceNeighbors().copyToHost();
    const auto bOwn = mesh.boundaryMesh().faceOwners().copyToHost();

    std::vector<std::vector<localIdx>> expected(static_cast<sizeType>(mesh.nCells()));
    for (localIdx f = 0; f < mesh.nInternalFaces(); ++f)
    {
        expected[static_cast<sizeType>(own.view()[f])].push_back(f);
        expected[static_cast<sizeType>(nei.view()[f])].push_back(f);
    }
    const auto expectedInternal = expected;
    for (localIdx bf = 0; bf < mesh.nBoundaryFaces(); ++bf)
    {
        expected[static_cast<sizeType>(bOwn.view()[bf])].push_back(mesh.nInternalFaces() + bf);
    }

    auto requireEqual = [](const SegmentedVector<localIdx, localIdx>& stencil, const auto& cells)
    {
        auto host = stencil.copyToHost();
        REQUIRE(host.numSegments() == static_cast<localIdx>(cells.size()));
        for (sizeType c = 0; c < cells.size(); ++c)
        {
            const auto faces = host.view().view(static_cast<localIdx>(c));
            REQUIRE(std::vector<localIdx>(faces.begin(), faces.end()) == cells[c]);
        }
    };
    requireEqual(fvcc::CellToFaceStencil(mesh).computeInternalStencil(), expectedInternal);

    const auto cellFaces = fvcc::readOrCreateCellFaces(mesh);
    requireEqual(*cellFaces, expected);
    REQUIRE(fvcc::readOrCreateCellFaces(mesh) == cellFaces);
}

}
