// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "../dsl/common.hpp"

namespace NeoN
{

TEST_CASE("Distributed2D")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // 2 x 2 partitioning of the unit square: totalRanks == ranksXPart^2, ranksXPart == ranksYPart.
    const localIdx totalRanks = 4;
    const localIdx nCells = 4; // nCells x nCells cells per part

    NeoN::mpi::Environment mpiEnviron;
    const auto rank = static_cast<localIdx>(mpiEnviron.rank());

    auto meshPart = create2DUniformMeshPart(exec, nCells, totalRanks, rank);

    SECTION("Has correct partitioned 2d mesh " + execName)
    {
        // nCells x nCells interior cells
        REQUIRE(meshPart.nCells() == nCells * nCells);
        // internal faces: x-normal (nCells-1)*nCells + y-normal nCells*(nCells-1)
        REQUIRE(meshPart.nInternalFaces() == 2 * nCells * (nCells - 1));
        REQUIRE(meshPart.isDistributed());

        // Every rank of a 2 x 2 grid is a corner: two regular and two processor patches.
        REQUIRE(meshPart.boundaryMesh().nBoundaries() == 2);
        REQUIRE(meshPart.procPatches().nPatches() == 2);
        REQUIRE(meshPart.nProcFaces() == 2 * nCells);
        REQUIRE(meshPart.nBoundaryFaces() == 2 * nCells);
    }

    SECTION("Has consistent local boundary geometry " + execName)
    {
        const scalar tol = 100 * std::numeric_limits<scalar>::epsilon();
        const auto& bMesh = meshPart.boundaryMesh();
        const auto owners = bMesh.faceOwners().copyToHost();
        const auto faceCenters = bMesh.faceCenters().copyToHost();
        const auto ownerCenters = bMesh.ownerCellCenters().copyToHost();
        const auto normals = bMesh.faceNormals().copyToHost();
        const auto delta = bMesh.delta().copyToHost();
        const auto deltaCoeffs = bMesh.deltaCoeffs().copyToHost();
        const auto cellCenters = meshPart.cellCenters().copyToHost();

        for (localIdx bfi = 0; bfi < meshPart.nBoundaryFaces(); ++bfi)
        {
            const auto d = faceCenters.view()[bfi] - ownerCenters.view()[bfi];
            REQUIRE(mag(ownerCenters.view()[bfi] - cellCenters.view()[owners.view()[bfi]]) < tol);
            REQUIRE(mag(delta.view()[bfi] - d) < tol);
            REQUIRE((d & normals.view()[bfi]) > 0);
            REQUIRE(deltaCoeffs.view()[bfi] * mag(d) == Catch::Approx(1.0));
        }
    }

    SECTION("Has consistent processor face geometry " + execName)
    {
        // a processor face points out of its owner, its neighbour is the ghost cell behind it
        const auto nInternal = static_cast<localIdx>(meshPart.nInternalFaces());
        const auto owners = meshPart.faceOwners().copyToHost();
        const auto neighbours = meshPart.faceNeighbors().copyToHost();
        const auto faceCenters = meshPart.faceCenters().copyToHost();
        const auto normals = meshPart.faceNormals().copyToHost();
        const auto cellCenters = meshPart.cellCenters().copyToHost();
        // the part lies at its global position in the unit square
        const scalar x0 = static_cast<scalar>(rank % 2) * 0.5;
        const scalar y0 = static_cast<scalar>(rank / 2) * 0.5;

        for (localIdx g = 0; g < static_cast<localIdx>(meshPart.nProcFaces()); ++g)
        {
            const auto facei = nInternal + g;
            REQUIRE(neighbours.view()[facei] == static_cast<label>(meshPart.nCells()) + g);
            const auto d = faceCenters.view()[facei] - cellCenters.view()[owners.view()[facei]];
            REQUIRE((d & normals.view()[facei]) > 0);
            const auto cf = faceCenters.view()[facei];
            REQUIRE(cf[0] >= x0 - 1e-12);
            REQUIRE(cf[0] <= x0 + 0.5 + 1e-12);
            REQUIRE(cf[1] >= y0 - 1e-12);
            REQUIRE(cf[1] <= y0 + 0.5 + 1e-12);
        }
    }

    SECTION("Has correct processor neighbours " + execName)
    {
        // Processor patches are ordered following the base patch order [xmin, xmax, ymin, ymax],
        // restricted to the shared (processor) sides.  rankX = rank % 2, rankY = rank / 2.
        SECTION_IF(rank == 0, "Rank 0 neighbours " + execName)
        {
            // xmax -> 1, ymax -> 2
            auto neighExp = std::vector<localIdx> {1, 2};
            REQUIRE(meshPart.procPatches().neighbourRank == neighExp);
        }
        SECTION_IF(rank == 1, "Rank 1 neighbours " + execName)
        {
            // xmin -> 0, ymax -> 3
            auto neighExp = std::vector<localIdx> {0, 3};
            REQUIRE(meshPart.procPatches().neighbourRank == neighExp);
        }
        SECTION_IF(rank == 2, "Rank 2 neighbours " + execName)
        {
            // xmax -> 3, ymin -> 0
            auto neighExp = std::vector<localIdx> {3, 0};
            REQUIRE(meshPart.procPatches().neighbourRank == neighExp);
        }
        SECTION_IF(rank == 3, "Rank 3 neighbours " + execName)
        {
            // xmin -> 2, ymin -> 1
            auto neighExp = std::vector<localIdx> {2, 1};
            REQUIRE(meshPart.procPatches().neighbourRank == neighExp);
        }
    }

    SECTION("Can create a communication pattern " + execName)
    {
        auto commPattern = computeCommunicationPattern(meshPart);
        // Each rank sends nCells faces to each of its two neighbours.
        REQUIRE(commPattern.sendCounts.back() == 2 * nCells);
    }
}

}
