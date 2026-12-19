// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <algorithm>

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"

namespace NeoN
{

namespace
{

/* Each processor patch of a part has a partner patch of the same size on the neighbour rank, whose
 * face k is the same face: the parts share the global coordinates, so the face centres agree.
 * Patches between the same two ranks match in order.
 */
void requireMatchingPatches(const std::vector<UnstructuredMesh>& parts)
{
    // the processor-face centres of the patches of part rank towards neighbour, in patch order
    auto centresTowards = [&](sizeType rank, sizeType neighbour)
    {
        const auto& part = parts[rank];
        const auto& patches = part.procPatches();
        const auto faceCentres = part.faceCenters().copyToHost();
        std::vector<std::vector<Vec3>> centres;
        for (sizeType patchi = 0; patchi < patches.neighbourRank.size(); ++patchi)
        {
            if (static_cast<sizeType>(patches.neighbourRank[patchi]) != neighbour) continue;
            const auto first = faceCentres.view().begin() + part.nInternalFaces();
            centres.emplace_back(
                first + patches.offset[patchi], first + patches.offset[patchi + 1]
            );
        }
        return centres;
    };

    for (sizeType rank = 0; rank < parts.size(); ++rank)
    {
        REQUIRE(parts[rank].nProcFaces() > 0);
        REQUIRE(centresTowards(rank, rank).empty());
        for (sizeType neighbour = 0; neighbour < rank; ++neighbour)
        {
            const auto here = centresTowards(rank, neighbour);
            const auto there = centresTowards(neighbour, rank);
            REQUIRE(here.size() == there.size());
            for (sizeType patchi = 0; patchi < here.size(); ++patchi)
            {
                REQUIRE(std::ranges::equal(here[patchi], there[patchi], ::Approx {1e-12}));
            }
        }
    }
}

}

TEST_CASE("Processor patches of neighbouring parts match")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const localIdx nCells = 3;
    std::vector<UnstructuredMesh> parts;

    SECTION("2 x 2 parts " + execName)
    {
        for (localIdx rank = 0; rank < 4; ++rank)
        {
            parts.push_back(create2DUniformMeshPart(exec, nCells, 4, rank));
        }
    }

    SECTION("3 x 1 parts " + execName)
    {
        for (localIdx rank = 0; rank < 3; ++rank)
        {
            parts.push_back(create2DUniformMeshPartX(exec, nCells, 3, rank));
        }
    }

    requireMatchingPatches(parts);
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

    // a mesh can be built for any rank, so only the exchange knows the own rank
    SECTION("the exchange rejects a patch to the own rank " + execName)
    {
        const auto mesh = create({{0, 1}, {0}, true});
        Vector<scalar> cells(exec, 3, 1.0);
        REQUIRE_THROWS(exchangeGhostCells(mesh, cells));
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
