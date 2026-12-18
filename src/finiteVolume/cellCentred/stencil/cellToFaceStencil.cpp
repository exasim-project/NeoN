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

/* @brief the cell-to-face stencil of all internal and the first nBoundaryFaces boundary faces */
SegmentedVector<localIdx, localIdx>
computeCellFaces(const UnstructuredMesh& mesh, const localIdx nBoundaryFaces)
{
    const auto exec = mesh.exec();
    const auto nCells = mesh.nCells();
    const auto nInternalFaces = mesh.nInternalFaces();

    const SerialExecutor serialExec;
    Vector<localIdx> nFacesPerCell(serialExec, nCells, 0);
    View<localIdx> nFacesPerCellView = nFacesPerCell.view();

    auto hostFaceOwners = mesh.faceOwners().copyToHost();
    auto hostFaceNeighbors = mesh.faceNeighbors().copyToHost();
    auto hostBoundaryOwners = mesh.boundaryMesh().faceOwners().copyToHost();
    const auto [hostFaceOwnersView, hostFaceNeighborsView, hostBoundaryOwnersView] =
        views(hostFaceOwners, hostFaceNeighbors, hostBoundaryOwners);

    for (localIdx i = 0; i < nInternalFaces; ++i)
    {
        ++nFacesPerCellView[hostFaceOwnersView[i]];
        ++nFacesPerCellView[hostFaceNeighborsView[i]];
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
    }
    for (localIdx bfi = 0; bfi < nBoundaryFaces; ++bfi)
    {
        const localIdx owner = hostBoundaryOwnersView[bfi];
        const auto segIdx = nFacesPerCellView[owner]++;
        stencilValues[segment[owner] + segIdx] = nInternalFaces + bfi;
    }

    return stencil.copyToExecutor(exec);
}

} // namespace

CellToFaceStencil::CellToFaceStencil(const UnstructuredMesh& mesh) : mesh_(mesh) {}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeInternalStencil() const
{
    return computeCellFaces(mesh_, 0);
}

SegmentedVector<localIdx, localIdx> CellToFaceStencil::computeStencil() const
{
    return computeCellFaces(mesh_, mesh_.boundaryMesh().faceOwners().size());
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
