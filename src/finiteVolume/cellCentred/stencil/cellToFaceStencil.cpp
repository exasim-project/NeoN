// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>
#include <memory>
#include <utility>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/cellToFaceStencil.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/executor/serialExecutor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/segmentedVector.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

namespace
{

/* @brief the cell-to-face stencil of all internal faces and, if asked for, of the processor and the
** physical boundary faces. Those have one owned cell only: ghost cells get no entry.
*/
SegmentedVector<localIdx, localIdx>
computeCellFaces(const UnstructuredMesh& mesh, const bool withProcFaces, const bool withBoundary)
{
    const auto exec = mesh.exec();
    const auto nCells = mesh.nCells();
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nProcFaces = withProcFaces ? toLocalIdx(mesh.nProcFaces()) : localIdx(0);
    const auto nBoundaryFaces = withBoundary ? toLocalIdx(mesh.nBoundaryFaces()) : localIdx(0);

    const SerialExecutor serialExec;
    Vector<localIdx> nFacesPerCell(serialExec, nCells, 0);
    View<localIdx> nFacesPerCellView = nFacesPerCell.view();

    auto hostFaceOwners = mesh.faceOwners().copyToHost();
    auto hostFaceNeighbors = mesh.faceNeighbors().copyToHost();
    auto hostBoundaryOwners = mesh.boundaryMesh().faceOwners().copyToHost();
    const auto [hostFaceOwnersView, hostFaceNeighborsView, hostBoundaryOwnersView] =
        views(hostFaceOwners, hostFaceNeighbors, hostBoundaryOwners);

    parallelFor(
        serialExec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            Kokkos::atomic_inc(&nFacesPerCellView[hostFaceOwnersView[i]]);
            Kokkos::atomic_inc(&nFacesPerCellView[hostFaceNeighborsView[i]]);
        },
        "countFacesPerCellInternal"
    );
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        ++nFacesPerCellView[hostFaceOwnersView[nInternalFaces + i]];
    }
    for (localIdx bfi = 0; bfi < nBoundaryFaces; ++bfi)
    {
        ++nFacesPerCellView[hostBoundaryOwnersView[bfi]];
    }

    SegmentedVector<localIdx, localIdx> stencil(nFacesPerCell);
    auto [stencilValues, segment] = stencil.views();

    fill(nFacesPerCell, 0); // reset nFacesPerCell

    // a serial loop over the faces keeps the faces of each cell in face order
    for (localIdx facei = 0; facei < nInternalFaces; ++facei)
    {
        localIdx owner = hostFaceOwnersView[facei];
        localIdx neigh = hostFaceNeighborsView[facei];

        const auto segIdxOwn = nFacesPerCellView[owner]++;
        const auto segIdxNei = nFacesPerCellView[neigh]++;

        auto segOwn = segment[owner] + segIdxOwn;
        auto segNei = segment[neigh] + segIdxNei;

            stencilValues[segOwn] = facei;
            stencilValues[segNei] = facei;
        },
        "computeStencilInternal"
    );
    const auto append = [&](const localIdx owner, const localIdx facei)
    { stencilValues[segment[owner] + nFacesPerCellView[owner]++] = facei; };
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        append(hostFaceOwnersView[nInternalFaces + i], nInternalFaces + i);
    }
    for (localIdx bfi = 0; bfi < nBoundaryFaces; ++bfi)
    {
        append(hostBoundaryOwnersView[bfi], nInternalFaces + nProcFaces + bfi);
    }

    return stencil.copyToExecutor(exec);
}

} // namespace

CellToFaceStencil::CellToFaceStencil(const UnstructuredMesh& mesh) : mesh_(mesh) {}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeInternalStencil() const
{
    return computeCellFaces(mesh_, false, false);
}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeGhostFaceStencil() const
{
    return computeCellFaces(mesh_, true, false);
}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeStencil() const
{
    return computeCellFaces(mesh_, true, true);
}

std::shared_ptr<const SegmentedVector<localIdx, localIdx>>
readOrCreateCellFaces(const UnstructuredMesh& mesh)
{
    using CellFaces = SegmentedVector<localIdx, localIdx>;
    auto& db = mesh.stencilDB();
    if (!db.contains("CellFaces"))
    {
        db.insert(
            std::string("CellFaces"),
            std::shared_ptr<const CellFaces>(
                std::make_shared<CellFaces>(CellToFaceStencil(mesh).computeStencil())
            )
        );
    }
    return db.get<std::shared_ptr<const CellFaces>>("CellFaces");
}

} // namespace NeoN::finiteVolume::cellCentred
