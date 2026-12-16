// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "../dsl/common.hpp"

namespace NeoN
{

// On a 2x2 partition every rank owns TWO processor patches (to two different
// neighbour ranks), ordered geometrically [xmin, xmax, ymin, ymax]. The off-diagonal
// sparsity colIdx[pfacei] must reference a global cell that lives on the neighbour
// rank that local processor face pfacei actually connects to. computeCommunicationPattern
// returns recvIdx grouped by ascending SOURCE rank, while local proc faces are in
// proc-patch (geometric) order; if the two orderings disagree the off-diagonal columns
// are swapped between patches. This test pins that.
TEST_CASE("OffDiagonal column mapping (2x2 multi-patch)")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const localIdx totalRanks = 4;
    const localIdx nCells = 4; // per part, so global cells per rank = nCells*nCells

    NeoN::mpi::Environment mpiEnviron;
    const auto rank = static_cast<localIdx>(mpiEnviron.rank());
    if (mpiEnviron.sizeRank() != totalRanks) return;

    auto meshPart = create2DUniformMeshPart(exec, nCells, totalRanks, rank);

    const localIdx nCellsPerRank = nCells * nCells;

    // Build the off-diagonal sparsity exactly as the assembler does.
    auto [sparsity, faceToMatrixAddr] =
        NeoN::la::createSparsityPatternFaceToMatrixAddress<NeoN::la::CsrSparsityPattern<localIdx>>(
            meshPart
        );
    auto offDiag =
        NeoN::la::createOffDiagonalSparsityPattern<NeoN::la::CsrSparsityPattern<localIdx>>(
            meshPart, *faceToMatrixAddr
        );

    auto colIdxH = offDiag->colIdxs().copyToHost();
    const auto colIdx = colIdxH.view();

    // colIdxs are stored in row-sorted order (ascending faceOwner). Use the row order's
    // writeIndex to translate from original proc-face index to its sorted position.
    auto rowOrderVec = NeoN::la::procFaceRowOrder(meshPart).writeIndex.copyToHost();
    const auto rowOrder = rowOrderVec.view();

    const auto& procPatches = meshPart.procPatches();

    SECTION("colIdx of each proc face lands on the patch's true neighbour rank " + execName)
    {
        // For each local processor face, determine the neighbour rank from its patch,
        // then assert colIdx falls in that rank's global cell range
        // [neigh*nCellsPerRank, (neigh+1)*nCellsPerRank).
        // colIdxs are stored in row-sorted order, so use rowOrder[pfacei] to look up
        // the column index for original proc face pfacei.
        for (localIdx p = 0; p < procPatches.nPatches(); ++p)
        {
            const auto sp = static_cast<sizeType>(p);
            const auto neigh = procPatches.neighbourRank[sp];
            const auto lo = neigh * nCellsPerRank;
            const auto hi = (neigh + 1) * nCellsPerRank;
            for (localIdx pfacei = procPatches.offset[sp]; pfacei < procPatches.offset[sp + 1];
                 ++pfacei)
            {
                const auto col = colIdx[rowOrder[pfacei]];
                INFO(
                    "rank " << rank << " patch " << p << " neigh " << neigh << " pfacei " << pfacei
                            << " colIdx " << col << " expected in [" << lo << "," << hi << ")"
                );
                REQUIRE(col >= lo);
                REQUIRE(col < hi);
            }
        }
    }
}

}
