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
 * Each part is built in its own local coordinates, so only the face centre along the shared patch,
 * its tangential part, is comparable across parts.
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
        const auto nBoundaryFaces = static_cast<localIdx>(part.nBoundaryFaces());
        const auto faceCenters = part.boundaryMesh().faceCenters().copyToHost();
        const auto owners = part.boundaryMesh().faceOwners().copyToHost();
        const auto normals = part.boundaryMesh().faceUnitNormals().copyToHost();
        const auto sendIdx = map.sendIdx.copyToHost();
        REQUIRE(map.nHalo() == static_cast<localIdx>(part.nProcBoundaryFaces()));

        std::vector<int> nthBlockTo(static_cast<sizeType>(nRanks), 0);
        for (localIdx b = 0; b < map.nBlocks(); ++b)
        {
            const auto sb = static_cast<sizeType>(b);
            const int partner = map.ranks[sb];
            REQUIRE(partner != rank);
            const auto& partnerMap = maps[static_cast<sizeType>(partner)];
            const auto& partnerPart = parts[static_cast<sizeType>(partner)];
            const auto partnerFaceCenters = partnerPart.boundaryMesh().faceCenters().copyToHost();
            const auto partnerBoundaryFaces = static_cast<localIdx>(partnerPart.nBoundaryFaces());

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
            REQUIRE(
                partnerMap.recvOffsets[spb + 1] - partnerMap.recvOffsets[spb] == nSend
            );
            for (localIdx k = 0; k < nSend; ++k)
            {
                const auto sendFace = nBoundaryFaces + map.sendOffsets[sb] + k;
                const auto recvFace = partnerBoundaryFaces + partnerMap.recvOffsets[spb] + k;
                REQUIRE(sendIdx.view()[map.sendOffsets[sb] + k] == owners.view()[sendFace]);
                const auto n = normals.view()[sendFace];
                const auto diff = faceCenters.view()[sendFace] - partnerFaceCenters.view()[recvFace];
                REQUIRE(mag(diff - (diff & n) * n) < 1e-12);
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

}
