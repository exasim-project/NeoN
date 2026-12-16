// SPDX-FileCopyrightText: 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <stdint.h>
#include <Kokkos_Core.hpp>
#include <memory>
#include <string>
#include <typeinfo>
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "NeoN/core/segmentedVector.hpp"
#include "NeoN/linearAlgebra/utilities.hpp"
#include "NeoN/linearAlgebra/cooSparsityPattern.hpp"
#include "NeoN/linearAlgebra/csrSparsityPattern.hpp"
#include "NeoN/linearAlgebra/faceToMatrixAddress.hpp"
#include "NeoN/helpers/exceptions.hpp"
#include "NeoN/core/array.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/error.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/executor/serialExecutor.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/linearAlgebra/sparsityView.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/distributed/communicationPattern.hpp"
#endif

namespace NeoN::la
{

void FaceToMatrixAddress::validate() const
{
    NF_ASSERT(ownerOffset_.exec() == neighbourOffset_.exec(), "Executors are not the same");
    NF_ASSERT(ownerOffset_.exec() == diagOffset_.exec(), "Executors are not the same");
    NF_ASSERT(
        ownerOffset_.size() == neighbourOffset_.size(),
        "ownerOffset and neighbourOffset must have the same size"
    );
}

FaceToMatrixAddress::FaceToMatrixAddress(
    Array<uint8_t> ownerOffset, Array<uint8_t> neighbourOffset, Array<uint8_t> diagOffset
)
    : ownerOffset_(std::move(ownerOffset)), neighbourOffset_(std::move(neighbourOffset)),
      diagOffset_(std::move(diagOffset))
{
    validate();
}

FaceToMatrixAddress::FaceToMatrixAddress(const FaceToMatrixAddress& mi)
    : ownerOffset_(mi.ownerOffset_), neighbourOffset_(mi.neighbourOffset_),
      diagOffset_(mi.diagOffset_)
{
    validate();
}

FaceToMatrixAddress FaceToMatrixAddress::copyToExecutor(Executor dstExec) const
{
    return {
        ownerOffset_.copyToExecutor(dstExec),
        neighbourOffset_.copyToExecutor(dstExec),
        diagOffset_.copyToExecutor(dstExec)
    };
}

FaceToMatrixView FaceToMatrixAddress::view(View<const localIdx> rowOffsView) const
{
    return FaceToMatrixView {
        ownerOffset_.view(), neighbourOffset_.view(), diagOffset_.view(), rowOffsView
    };
}

const NeoN::Array<uint8_t>& FaceToMatrixAddress::ownerOffset() const { return ownerOffset_; }

const NeoN::Array<uint8_t>& FaceToMatrixAddress::neighbourOffset() const
{
    return neighbourOffset_;
}

const NeoN::Array<uint8_t>& FaceToMatrixAddress::diagOffset() const { return diagOffset_; }

NeoN::Array<uint8_t>& FaceToMatrixAddress::ownerOffset() { return ownerOffset_; }

NeoN::Array<uint8_t>& FaceToMatrixAddress::neighbourOffset() { return neighbourOffset_; }

NeoN::Array<uint8_t>& FaceToMatrixAddress::diagOffset() { return diagOffset_; }

// ---------------------------------------------------------------------------
// Internal helpers for building the sparsity data from a mesh
// ---------------------------------------------------------------------------

const ProcFaceRowOrder& procFaceRowOrder(const UnstructuredMesh& mesh)
{
    auto& db = mesh.stencilDB();
    const std::string key = "ProcFaceRowOrder";
    if (!db.contains(key))
    {
        const auto nInternalFaces = toLocalIdx(mesh.nInternalFaces());
        const auto nProcFaces = toLocalIdx(mesh.nProcFaces());
        const auto ownersH = mesh.faceOwners().copyToHost();
        const auto owners = ownersH.view();
        std::vector<localIdx> sortPerm(static_cast<sizeType>(nProcFaces));
        std::iota(sortPerm.begin(), sortPerm.end(), localIdx(0));
        std::stable_sort(
            sortPerm.begin(),
            sortPerm.end(),
            [&](localIdx a, localIdx b)
            { return owners[nInternalFaces + a] < owners[nInternalFaces + b]; }
        );
        std::vector<localIdx> writeIndex(static_cast<sizeType>(nProcFaces));
        for (localIdx j = 0; j < nProcFaces; ++j)
        {
            writeIndex[static_cast<sizeType>(sortPerm[static_cast<sizeType>(j)])] = j;
        }
        db.insert(
            key,
            std::make_shared<const ProcFaceRowOrder>(ProcFaceRowOrder {
                std::move(sortPerm), Vector<localIdx>(mesh.exec(), std::move(writeIndex))
            })
        );
    }
    return *db.get<std::shared_ptr<const ProcFaceRowOrder>>(key);
}

/** @brief */
template<typename IndexType>
void setBoundarySparsityPatternImpl(
    const UnstructuredMesh& mesh,
    const Array<uint8_t>& diagOffs,
    Vector<IndexType>& rowIdx,
    Vector<IndexType>& colIdx
)
{
    const auto exec = mesh.exec();
    // The physical boundary faces, then the processor faces, so each proc face's diagonal
    // contribution can be recorded in boundaryMatrix and reversed by removeBoundaryContributions;
    // in serial nProcFaces() == 0 so the pattern holds the physical faces only.
    const auto nBoundaryFaces = toLocalIdx(mesh.nBoundaryFaces());
    const auto nInternalFaces = toLocalIdx(mesh.nInternalFaces());
    const auto nEntries = nBoundaryFaces + toLocalIdx(mesh.nProcFaces());
    const auto diagOffsV = diagOffs.view();
    const auto [bFaceCellsV, faceOwnersV] =
        views(mesh.boundaryMesh().faceOwners(), mesh.faceOwners());
    NF_ASSERT(nEntries == rowIdx.size(), "Inconsistent size");
    NF_ASSERT(nEntries == colIdx.size(), "Inconsistent size");

    auto rowIdxV = rowIdx.view();
    auto colIdxV = colIdx.view();
    parallelFor(
        exec,
        {0, nEntries},
        NEON_LAMBDA(const localIdx i) {
            const localIdx celli = i < nBoundaryFaces
                                     ? bFaceCellsV[i]
                                     : faceOwnersV[nInternalFaces + i - nBoundaryFaces];
            colIdxV[i] = celli + diagOffsV[celli]; // TODO the meaning of colIdxV  is
                                                   // currently unused and undefined
            rowIdxV[i] = celli;
        },
        "setSparsityPatternFaceToMatrixAddress::setBoundarySparsity"
    );
}


template<typename IndexType>
void setOffDiagonalSparsityPatternImpl(
    const UnstructuredMesh& mesh,
    const std::vector<int>& recvIdx,
    Vector<IndexType>& rowIdx,
    Vector<IndexType>& colIdx
)
{
    const auto exec = mesh.exec();
    const auto nInternalFaces = toLocalIdx(mesh.nInternalFaces());
    const auto nProcFaces = mesh.nProcFaces();
    const auto faceCellsV = mesh.faceOwners().view();
    NF_ASSERT(nProcFaces == rowIdx.size(), "Inconsistent size");
    NF_ASSERT(nProcFaces == colIdx.size(), "Inconsistent size");
    NF_ASSERT(nProcFaces == recvIdx.size(), "Inconsistent size");

    std::vector<IndexType> recvIdxTyped(recvIdx.begin(), recvIdx.end());
    Vector<IndexType> recvIdxDevice(exec, std::move(recvIdxTyped));
    const auto recvIdxV = recvIdxDevice.view();

    auto rowIdxV = rowIdx.view();
    auto colIdxV = colIdx.view();
    const auto rowOrderV = procFaceRowOrder(mesh).writeIndex.view();
    parallelFor(
        exec,
        {0, nProcFaces},
        NEON_LAMBDA(const localIdx pfacei) {
            const localIdx sortedIdx = rowOrderV[pfacei];
            localIdx celli = faceCellsV[nInternalFaces + pfacei];
            // Store the local row index in sorted (ascending owner) order. The global offset is
            // intentionally not applied: Ginkgo distributed matrix assembly expects local rows.
            rowIdxV[sortedIdx] = celli;
            // The column index stays global (it identifies a remote cell).
            colIdxV[sortedIdx] = recvIdxV[pfacei];
        },
        "setOffDiagonalSparsityPatternImpl"
    );
}


template<typename IndexType>
void setSparsityPatternFaceToMatrixAddressSerial(
    const UnstructuredMesh& mesh,
    Array<uint8_t>& diagOffs,
    Array<uint8_t>& ownOffs,
    Array<uint8_t>& neiOffs,
    Vector<IndexType>& rowOffs,
    Vector<IndexType>& colIdx
)
{
    // TODO: currently the whole algorithm is performed in serial on the host
    // move it to executor
    const auto nInternalFaces = mesh.nInternalFaces();
    auto nCells = mesh.nCells();

    // start with one to include the diagonal
    auto nFacesPerCellH = Vector<localIdx>(SerialExecutor {}, nCells, 1);
    auto [neiOffsetH, ownOffsetH, diagOffsetH, faceOwnH, faceNeiH] =
        copyToHosts(neiOffs, ownOffs, diagOffs, mesh.faceOwners(), mesh.faceNeighbors());

    auto [nFacesPerCellHV, neiOffsetHV, ownOffsetHV, diagOffsetHV, faceOwnHV, faceNeiHV] =
        views(nFacesPerCellH, neiOffsetH, ownOffsetH, diagOffsetH, faceOwnH, faceNeiH);

    // accumulate number non-zeros per row
    // only the internalfaces define the sparsity pattern
    // get the number of faces per cell to allocate the correct size
    parallelFor(
        SerialExecutor {},
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            // hit on performance on serial
            auto own = faceOwnHV[facei];
            auto nei = faceNeiHV[facei];

            Kokkos::atomic_inc(&nFacesPerCellHV[own]);
            Kokkos::atomic_inc(&nFacesPerCellHV[nei]);
        },
        "setSparsityPatternFaceToMatrixAddress::accumulateNonZeros"
    );

    // get number of total non-zeros
    auto rowOffsH = rowOffs.copyToHost();
    auto rowOffsHV = rowOffsH.view();
    segmentsFromIntervals(nFacesPerCellH, rowOffsH);
    auto colIdxH = colIdx.copyToHost();
    auto colIdxHV = colIdxH.view();
    fill(nFacesPerCellH, 0); // reset nFacesPerCell

    // compute the lower triangular part of the matrix
    parallelFor(
        SerialExecutor {},
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            auto nei = faceNeiHV[facei];
            auto own = faceOwnHV[facei];

            // TODO this is probably inherently serial
            // return the oldValues
            // hit on performance on serial
            auto segIdxNei = Kokkos::atomic_fetch_add(&nFacesPerCellHV[nei], 1);
            neiOffsetHV[facei] = static_cast<uint8_t>(segIdxNei);

            auto startSegNei = rowOffsHV[nei];
            // neighbour --> current cell
            // colIdx for row[neighbour] stores owner as a column entry
            Kokkos::atomic_store(&colIdxHV[startSegNei + segIdxNei], own);
        },
        "setSparsityPatternFaceToMatrixAddress::computeLowerTriangular"
    );

    map(
        nFacesPerCellH,
        NEON_LAMBDA(const localIdx celli) {
            auto nFaces = nFacesPerCellHV[celli];
            // store number of lower entries as diagonal offset
            diagOffsetHV[celli] = static_cast<uint8_t>(nFaces);
            colIdxHV[rowOffsHV[celli] + nFaces] = celli;
            return nFaces + 1;
        }
    );

    // compute the upper triangular part of the matrix
    parallelFor(
        SerialExecutor {},
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            auto nei = faceNeiHV[facei];
            auto own = faceOwnHV[facei];

            // return the oldValues
            // hit on performance on serial
            auto segIdxOwn =
                static_cast<uint8_t>(Kokkos::atomic_fetch_add(&nFacesPerCellHV[own], 1));
            ownOffsetHV[facei] = segIdxOwn;

            auto startSegOwn = rowOffsHV[own];
            // owner --> current cell
            // colIdx --> needs to be store the neighbour
            Kokkos::atomic_store(&colIdxHV[startSegOwn + segIdxOwn], nei);
        },
        "setSparsityPatternFaceToMatrixAddress::computeUpperTriangular"
    );

    // NOTE copy back to device
    const auto exec = mesh.exec();
    ownOffs = ownOffsetH.copyToExecutor(exec);
    neiOffs = neiOffsetH.copyToExecutor(exec);
    diagOffs = diagOffsetH.copyToExecutor(exec);
    colIdx = colIdxH.copyToExecutor(exec);
    rowOffs = rowOffsH.copyToExecutor(exec);
}

template<typename SparsityType>
std::pair<std::shared_ptr<const SparsityType>, std::shared_ptr<const FaceToMatrixAddress>>
createSparsityPatternFaceToMatrixAddress(const UnstructuredMesh& mesh)
{
    using IndexType = typename SparsityType::SparsityIndexType;
    const auto exec = mesh.exec();
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nCells = mesh.nCells();
    Array<uint8_t> diagOffs(exec, nCells, 0);
    Array<uint8_t> ownOffs(exec, nInternalFaces, 0);
    Array<uint8_t> neiOffs(exec, nInternalFaces, 0);
    Vector<IndexType> rowOffs(exec, nCells + 1, 0);
    Vector<IndexType> colIdx(exec, nCells + 2 * nInternalFaces, 0);

    setSparsityPatternFaceToMatrixAddressSerial(mesh, diagOffs, ownOffs, neiOffs, rowOffs, colIdx);
    auto sp = std::make_shared<const SparsityType>(
        std::move(colIdx), std::move(rowOffs), Dimensions {toLocalIdx(nCells), toLocalIdx(nCells)}
    );
    auto faceToMatrixAddress =
        std::make_shared<const FaceToMatrixAddress>(ownOffs, neiOffs, diagOffs);
    return {sp, faceToMatrixAddress};
}

// COO specialization: internal algorithm produces CSR-style rowOffs, so we must expand
// them to flat per-NNZ row indices as required by CooSparsityPattern.
template<>
std::pair<
    std::shared_ptr<const CooSparsityPattern<localIdx>>,
    std::shared_ptr<const FaceToMatrixAddress>>
createSparsityPatternFaceToMatrixAddress<CooSparsityPattern<localIdx>>(const UnstructuredMesh& mesh)
{
    const auto exec = mesh.exec();
    const auto nInternalFaces = mesh.nInternalFaces();
    const auto nCells = mesh.nCells();
    const localIdx nnz = toLocalIdx(nCells + 2 * nInternalFaces);
    Array<uint8_t> diagOffs(exec, nCells, 0);
    Array<uint8_t> ownOffs(exec, nInternalFaces, 0);
    Array<uint8_t> neiOffs(exec, nInternalFaces, 0);
    Vector<localIdx> rowOffs(exec, nCells + 1, 0);
    Vector<localIdx> colIdx(exec, nnz, 0);

    setSparsityPatternFaceToMatrixAddressSerial(mesh, diagOffs, ownOffs, neiOffs, rowOffs, colIdx);

    // Convert CSR rowOffs → COO flat row indices
    Vector<localIdx> cooRowIdx(exec, nnz, 0);
    {
        auto rowOffsH = rowOffs.copyToHost();
        auto cooRowIdxH = cooRowIdx.copyToHost();
        const auto rowOffsHV = rowOffsH.view();
        auto cooRowIdxHV = cooRowIdxH.view();
        const auto nCells = toLocalIdx(mesh.nCells());

        for (localIdx r = 0; r < nCells; r++)
            for (localIdx j = rowOffsHV[r]; j < rowOffsHV[r + 1]; j++)
                cooRowIdxHV[j] = r;
        cooRowIdx = cooRowIdxH.copyToExecutor(exec);
    }

    auto sp = std::make_shared<const CooSparsityPattern<localIdx>>(
        std::move(colIdx), std::move(cooRowIdx), Dimensions {toLocalIdx(nCells), toLocalIdx(nCells)}
    );
    auto faceToMatrixAddress =
        std::make_shared<const FaceToMatrixAddress>(ownOffs, neiOffs, diagOffs);
    return {sp, faceToMatrixAddress};
}

template<>
std::shared_ptr<const CooSparsityPattern<localIdx>>
createBoundarySparsityPattern<CooSparsityPattern<localIdx>>(
    const UnstructuredMesh& mesh, const FaceToMatrixAddress& faceToMatrixAddress
)
{
    const auto exec = mesh.exec();
    const auto nBoundaryFaces = mesh.nBoundaryFaces() + mesh.nProcFaces();
    Vector<localIdx> rowIdx(exec, nBoundaryFaces, 0);
    Vector<localIdx> colIdx(exec, nBoundaryFaces, 0);
    setBoundarySparsityPatternImpl(mesh, faceToMatrixAddress.diagOffset(), rowIdx, colIdx);
    return std::make_shared<const CooSparsityPattern<localIdx>>(
        std::move(colIdx),
        std::move(rowIdx),
        Dimensions {toLocalIdx(mesh.nCells()), toLocalIdx(mesh.nCells())}
    );
}


template<>
std::shared_ptr<const CsrSparsityPattern<localIdx>>
createBoundarySparsityPattern<CsrSparsityPattern<localIdx>>(
    const UnstructuredMesh& mesh, const FaceToMatrixAddress& faceToMatrixAddress
)
{
    const auto exec = mesh.exec();
    const auto nBoundaryFaces = mesh.nBoundaryFaces() + mesh.nProcFaces();
    Vector<localIdx> rowIdx(exec, nBoundaryFaces, 0);
    Vector<localIdx> colIdx(exec, nBoundaryFaces, 0);
    setBoundarySparsityPatternImpl(mesh, faceToMatrixAddress.diagOffset(), rowIdx, colIdx);
    auto rowPtrs = rowsToRowOffs(rowIdx);
    return std::make_shared<const CsrSparsityPattern<localIdx>>(
        std::move(colIdx),
        std::move(rowPtrs),
        Dimensions {toLocalIdx(mesh.nCells()), toLocalIdx(nBoundaryFaces)}
    );
}

template<>
std::shared_ptr<const CooSparsityPattern<localIdx>>
createOffDiagonalSparsityPattern<CooSparsityPattern<localIdx>>(
    const UnstructuredMesh& mesh, const FaceToMatrixAddress& /* faceToMatrixAddress */
)
{
    const auto exec = mesh.exec();
    const auto nProcFaces = mesh.nProcFaces();
    Vector<localIdx> rowIdx(exec, nProcFaces, 0);
    Vector<localIdx> colIdx(exec, nProcFaces, 0);

#ifdef NF_WITH_MPI_SUPPORT
    auto recvIdx = NeoN::computeCommunicationPattern(mesh).recvIdx;
#else
    std::vector<int> recvIdx;
#endif
    setOffDiagonalSparsityPatternImpl(mesh, recvIdx, rowIdx, colIdx);
    return std::make_shared<const CooSparsityPattern<localIdx>>(
        std::move(colIdx),
        std::move(rowIdx),
        Dimensions {toLocalIdx(mesh.nCells()), toLocalIdx(nProcFaces)}
    );
}

template<>
std::shared_ptr<const CsrSparsityPattern<localIdx>>
createOffDiagonalSparsityPattern<CsrSparsityPattern<localIdx>>(
    const UnstructuredMesh& mesh, const FaceToMatrixAddress& /* faceToMatrixAddress */
)
{
    const auto exec = mesh.exec();
    const auto nProcFaces = mesh.nProcFaces();
    Vector<localIdx> rowIdx(exec, nProcFaces, 0);
    Vector<localIdx> colIdx(exec, nProcFaces, 0);

#ifdef NF_WITH_MPI_SUPPORT
    auto recvIdx = NeoN::computeCommunicationPattern(mesh).recvIdx;
#else
    std::vector<int> recvIdx;
#endif
    setOffDiagonalSparsityPatternImpl(mesh, recvIdx, rowIdx, colIdx);
    auto rowPtrs = rowsToRowOffs(rowIdx);
    return std::make_shared<const CsrSparsityPattern<localIdx>>(
        std::move(colIdx),
        std::move(rowPtrs),
        Dimensions {toLocalIdx(mesh.nCells()), toLocalIdx(nProcFaces)}
    );
}

template<typename SystemSparsityType, typename BoundarySparsityType>
SharedSparsityBundle<SystemSparsityType, BoundarySparsityType>
readOrCreateSparsityBundle(const UnstructuredMesh& mesh)
{
    using Bundle = SharedSparsityBundle<SystemSparsityType, BoundarySparsityType>;

    // Type-specific cache key so different sparsity-type combinations (CSR system vs COO boundary,
    // and the index type) cache separately and never collide. typeid().name() disambiguates them.
    const std::string key = std::string("SharedSparsityBundle<") + typeid(SystemSparsityType).name()
                          + "," + typeid(BoundarySparsityType).name() + ">";

    // NOTE mesh.stencilDB() is mutable and not thread-safe; this matches the GeometryScheme cache
    // and is acceptable for CPU-serial v1. No locking is added here.
    auto& db = mesh.stencilDB();
    if (!db.contains(key))
    {
        auto [systemSparsity, faceToMatrixAddress] =
            createSparsityPatternFaceToMatrixAddress<SystemSparsityType>(mesh);
        auto boundarySparsity =
            createBoundarySparsityPattern<BoundarySparsityType>(mesh, *faceToMatrixAddress);
        db.insert(
            key,
            std::make_shared<const Bundle>(
                std::move(systemSparsity),
                std::move(faceToMatrixAddress),
                std::move(boundarySparsity)
            )
        );
    }
    // Return a (cheap) copy of the cached bundle: three shared_ptrs to immutable topology.
    return *db.get<std::shared_ptr<const Bundle>>(key);
}

// TODO currently CSR is hardcoded here
template std::pair<
    std::shared_ptr<const CsrSparsityPattern<localIdx>>,
    std::shared_ptr<const FaceToMatrixAddress>>
createSparsityPatternFaceToMatrixAddress<CsrSparsityPattern<localIdx>>(const UnstructuredMesh&);

// Production combination: CSR system sparsity + COO boundary sparsity (used by every solver via
// the default createEmptyLinearSystem<ValueType>). The remaining two combinations are exercised by
// the createEmptyLinearSystem<...,CSRMatrix,CSRMatrix> / <...,COOMatrix,COOMatrix> test overloads.
template SharedSparsityBundle<CsrSparsityPattern<localIdx>, CooSparsityPattern<localIdx>>
readOrCreateSparsityBundle<
    CsrSparsityPattern<localIdx>,
    CooSparsityPattern<localIdx>>(const UnstructuredMesh&);

template SharedSparsityBundle<CsrSparsityPattern<localIdx>, CsrSparsityPattern<localIdx>>
readOrCreateSparsityBundle<
    CsrSparsityPattern<localIdx>,
    CsrSparsityPattern<localIdx>>(const UnstructuredMesh&);

template SharedSparsityBundle<CooSparsityPattern<localIdx>, CooSparsityPattern<localIdx>>
readOrCreateSparsityBundle<
    CooSparsityPattern<localIdx>,
    CooSparsityPattern<localIdx>>(const UnstructuredMesh&);

}
