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
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/segmentedVector.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

namespace
{

SegmentedVector<localIdx, localIdx>
computeStencil(const UnstructuredMesh& mesh, const bool withProcFaces)
{
    const auto exec = mesh.exec();
    const auto nCells = mesh.nCells();
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcFaces = withProcFaces ? mesh.nProcBoundaryFaces() : localIdx(0);
    auto hostBoundaryOwners = mesh.boundaryMesh().faceOwners().copyToHost();
    const auto hostBoundaryOwnersView = hostBoundaryOwners.view();

    const SerialExecutor serialExec;
    Vector<localIdx> nFacesPerCell(serialExec, nCells, 0);
    View<localIdx> nFacesPerCellView = nFacesPerCell.view();

    auto hostFaceOwners = mesh.faceOwners().copyToHost();
    auto hostFaceNeighbors = mesh.faceNeighbors().copyToHost();
    const auto [hostFaceOwnersView, hostFaceNeighborsView] =
        views(hostFaceOwners, hostFaceNeighbors);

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
        ++nFacesPerCellView[hostBoundaryOwnersView[nBoundaryFaces + i]];
    }

    SegmentedVector<localIdx, localIdx> stencil(nFacesPerCell);
    auto [stencilValues, segment] = stencil.views();

    fill(nFacesPerCell, 0); // reset nFacesPerCell

    // TODO on GPU this might lead to undefined order
    // find an implementation that guarantees the correct order
    parallelFor(
        serialExec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            localIdx owner = hostFaceOwnersView[facei];
            localIdx neigh = hostFaceNeighborsView[facei];

            const auto segIdxOwn = Kokkos::atomic_fetch_inc(&nFacesPerCellView[owner]);
            const auto segIdxNei = Kokkos::atomic_fetch_inc(&nFacesPerCellView[neigh]);

            auto segOwn = segment[owner] + segIdxOwn;
            auto segNei = segment[neigh] + segIdxNei;

            stencilValues[segOwn] = facei;
            stencilValues[segNei] = facei;
        },
        "computeStencilInternal"
    );
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        const localIdx owner = hostBoundaryOwnersView[nBoundaryFaces + i];
        stencilValues[segment[owner] + nFacesPerCellView[owner]++] = nInternalFaces + i;
    }

    return stencil.copyToExecutor(exec);
}

} // namespace

CellToFaceStencil::CellToFaceStencil(const UnstructuredMesh& mesh) : mesh_(mesh) {}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeInternalStencil() const
{
    return computeStencil(mesh_, false);
}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeGhostFaceStencil() const
{
    return computeStencil(mesh_, true);
}

} // namespace NeoN::finiteVolume::cellCentred
