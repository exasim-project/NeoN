// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"
#include "NeoN/mesh/unstructured/haloMap.hpp"

namespace NeoN
{

namespace
{

/* Every block a rank sends has a block of the same length on its partner that receives it, and
 * entry k of both belongs to the same face: the processor face whose owner sends is the processor
 * face of the partner whose ghost receives. Blocks between the same two ranks match in order.
 * The parts share the global coordinates, so both processor faces have the same face centre.
 */
void requireMatchingHaloMaps(const std::vector<UnstructuredMesh>& parts)
{
    const auto nRanks = static_cast<int>(parts.size());
    std::vector<HaloMap> maps;
    for (const auto& part : parts)
    {
        maps.push_back(procFaceHaloMap(part, true));
    }

    for (int rank = 0; rank < nRanks; ++rank)
    {
        const auto& map = maps[static_cast<sizeType>(rank)];
        const auto& part = parts[static_cast<sizeType>(rank)];
        const auto nInternalFaces = static_cast<localIdx>(part.nInternalFaces());
        const auto faceCenters = part.faceCenters().copyToHost();
        const auto owners = part.faceOwners().copyToHost();
        const auto sendIdx = map.sendIdx.copyToHost();
        REQUIRE(map.nHalo() == static_cast<localIdx>(part.nProcFaces()));

        std::vector<int> nthBlockTo(static_cast<sizeType>(nRanks), 0);
        for (localIdx b = 0; b < map.nBlocks(); ++b)
        {
            const auto sb = static_cast<sizeType>(b);
            const int partner = map.ranks[sb];
            REQUIRE(partner != rank);
            const auto& partnerMap = maps[static_cast<sizeType>(partner)];
            const auto& partnerPart = parts[static_cast<sizeType>(partner)];
            const auto partnerFaceCenters = partnerPart.faceCenters().copyToHost();
            const auto partnerInternalFaces = static_cast<localIdx>(partnerPart.nInternalFaces());

            // the n-th block from rank to partner is received by the n-th block of partner
            // from rank
            int seen = 0;
            int partnerBlock = -1;
            for (localIdx pb = 0; pb < partnerMap.nBlocks(); ++pb)
            {
                if (partnerMap.ranks[static_cast<sizeType>(pb)] != rank) continue;
                if (seen++ == nthBlockTo[static_cast<sizeType>(partner)])
                {
                    partnerBlock = static_cast<int>(pb);
                    break;
                }
            }
            nthBlockTo[static_cast<sizeType>(partner)]++;
            REQUIRE(partnerBlock >= 0);

            const auto spb = static_cast<sizeType>(partnerBlock);
            const auto nSend = map.sendOffsets[sb + 1] - map.sendOffsets[sb];
            REQUIRE(partnerMap.recvOffsets[spb + 1] - partnerMap.recvOffsets[spb] == nSend);
            for (localIdx k = 0; k < nSend; ++k)
            {
                const auto sendFace = nInternalFaces + map.sendOffsets[sb] + k;
                const auto recvFace = partnerInternalFaces + partnerMap.recvOffsets[spb] + k;
                REQUIRE(sendIdx.view()[map.sendOffsets[sb] + k] == owners.view()[sendFace]);
                const auto diff =
                    faceCenters.view()[sendFace] - partnerFaceCenters.view()[recvFace];
                REQUIRE(mag(diff) < 1e-12);
            }
        }
    }
}

}

TEST_CASE("HaloMap")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const localIdx nCells = 3;

    SECTION("2 x 2 parts exchange matching blocks " + execName)
    {
        std::vector<UnstructuredMesh> parts;
        for (localIdx rank = 0; rank < 4; ++rank)
        {
            parts.push_back(create2DUniformMeshPart(exec, nCells, 4, rank));
        }
        requireMatchingHaloMaps(parts);
    }

    SECTION("3 x 1 parts exchange matching blocks " + execName)
    {
        std::vector<UnstructuredMesh> parts;
        for (localIdx rank = 0; rank < 3; ++rank)
        {
            parts.push_back(create2DUniformMeshPartX(exec, nCells, 3, rank));
        }
        requireMatchingHaloMaps(parts);
    }

    SECTION("the face map sends the processor faces themselves " + execName)
    {
        const auto part = create2DUniformMeshPart(exec, nCells, 4, 0);
        const auto map = procFaceHaloMap(part, false);
        const auto sendIdx = map.sendIdx.copyToHost();
        for (localIdx i = 0; i < map.nHalo(); ++i)
        {
            REQUIRE(sendIdx.view()[i] == i);
        }
    }
}


TEST_CASE("UnstructuredMesh processor faces validate")
{
    using namespace NeoN;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    // two cells in x, the face between them is internal; on the right of cell 1 a processor
    // face with the ghost cell 2 behind it. A mesh with processor faces needs MPI, so the test
    // lives here rather than in the serial unstructuredMesh test.
    auto create = [exec](
                      ProcessorPatches procPatches,
                      std::optional<ProcessorFaceGeometry> procGeometry = std::nullopt
                  )
    {
        const auto base = create1DUniformMesh(exec, 2);
        return UnstructuredMesh(
            exec,
            base.points(),
            base.cellVolumes(),
            base.cellCenters(),
            {exec, {{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}}},
            {exec, {{0.5, 0.0, 0.0}, {1.0, 0.0, 0.0}}},
            {exec, {1.0, 1.0}},
            {exec, {0, 1}},
            {exec, {1, 2}},
            base.boundaryMesh(),
            std::move(procPatches),
            std::move(procGeometry)
        );
    };
    auto geometry = [exec](scalar weight, scalar deltaCoeff, localIdx n = 1)
    {
        return ProcessorFaceGeometry {
            {exec, static_cast<sizeType>(n), weight},
            {exec, static_cast<sizeType>(n), deltaCoeff},
            {exec, static_cast<sizeType>(n), zero<Vec3>()}
        };
    };

    SECTION("places the processor faces behind the internal faces " + execName)
    {
        const auto mesh = create({{0, 1}, {1}, true}, geometry(0.5, 2.0));
        REQUIRE(mesh.nInternalFaces() == 1);
        REQUIRE(mesh.nProcFaces() == 1);
        REQUIRE(mesh.nGhostCells() == 1);
        REQUIRE(mesh.isDistributed());
    }

    SECTION("lists the processor faces of a cell before its boundary faces " + execName)
    {
        const auto mesh = create({{0, 1}, {1}, true}, geometry(0.5, 2.0));
        auto cellFaces =
            finiteVolume::cellCentred::CellToFaceStencil(mesh).computeStencil().copyToHost();
        const auto cellFacesView = cellFaces.view();
        const auto cell0 = cellFacesView.view(0);
        const auto cell1 = cellFacesView.view(1);
        REQUIRE(cellFaces.numSegments() == 2); // no entry for the ghost cell
        REQUIRE(std::vector<localIdx>(cell0.begin(), cell0.end()) == std::vector<localIdx> {0, 2});
        REQUIRE(
            std::vector<localIdx>(cell1.begin(), cell1.end()) == std::vector<localIdx> {0, 1, 3}
        );
    }

    SECTION("rejects inconsistent sizes " + execName)
    {
        REQUIRE_THROWS(create({{0, 1}, {}, true}));  // no neighbour rank
        REQUIRE_THROWS(create({{0, 3}, {1}, true})); // more faces than neighbours
        REQUIRE_THROWS(create({{0, 1}, {1}}));       // not a decomposed mesh
        REQUIRE_THROWS(create({{0, 1}, {1}, true}, geometry(0.5, 2.0, 2))); // geometry size
    }

#ifdef NF_DEBUG
    SECTION("rejects inconsistent processor face geometry " + execName)
    {
        REQUIRE_THROWS(create({{0, 1}, {1}, true}, geometry(0.0, 2.0))); // weight zero
        REQUIRE_THROWS(create({{0, 1}, {1}, true}, geometry(1.5, 2.0))); // weight above one
        REQUIRE_THROWS(create({{0, 1}, {1}, true}, geometry(0.5, 0.0))); // deltaCoeffs not positive
    }
#endif
}

}
