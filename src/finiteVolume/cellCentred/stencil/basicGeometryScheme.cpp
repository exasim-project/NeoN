// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <utility>
#include <vector>

#include "NeoN/core/error.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/basicGeometryScheme.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/mpi/environment.hpp"
#include "NeoN/core/mpi/operators.hpp"
#endif

namespace NeoN::finiteVolume::cellCentred
{

// Over-relaxed non-orthogonal correction clamp factor: bounds nonOrthDeltaCoeffs
// away from a vanishing denominator on highly skewed faces.
// 0.05 is the conventional over-relaxed non-orthogonal clamp value.
constexpr scalar NON_ORTH_DELTA_CLAMP = 0.05;

#ifdef NF_WITH_MPI_SUPPORT
namespace
{

/** @brief Returns the [start, end) face-index ranges of all processor boundary patches in
 *  the order they appear in the boundary mesh offset array. */
std::vector<std::pair<localIdx, localIdx>> collectProcPatchRanges(const UnstructuredMesh& mesh)
{
    const auto& bMesh = mesh.boundaryMesh();
    const auto& off = bMesh.offset();
    const auto nBounds = bMesh.nBoundaries();
    const auto nProcPatches = bMesh.nProcBoundaryPatches();

    std::vector<std::pair<localIdx, localIdx>> ranges;
    ranges.reserve(static_cast<sizeType>(nProcPatches));
    for (localIdx i = nBounds - nProcPatches; i < nBounds; ++i)
        ranges.push_back({off[static_cast<sizeType>(i)], off[static_cast<sizeType>(i + 1)]});
    return ranges;
}

// Tag for the geometry-scheme processor neighbour-cell-centre halo exchange.
constexpr mpi_label_t PROC_NEIGHBOUR_CENTRE_TAG = 0x6763; // 'gc'

/** @brief Exchanges owner cell centres across processor boundaries: each rank sends, for every
 *  processor face, the centre of the cell owning that face, and receives the neighbouring rank's
 *  owner-cell centre. The returned device Vector (size nProcBoundaryFaces) holds, per processor
 *  face, the centre of the cell on the far side of the rank boundary (Cnei), in the frame of the
 *  local face: plain processor patches share the global coordinate system; across a translational
 *  periodic pair the centre is translated by the period. Enables exact owner-to-neighbour geometry
 * (|Cnei - Cown|, non-orth correction) at processor faces on non-orthogonal meshes. This is the
 * single proc-face exchange per geometry update: weights, nonOrthDeltaCoeffs and the correction
 * vectors are all derived locally from Cnei (the neighbour face-normal distance is |n . (Cf -
 * Cnei)|, not a separate exchange). */
Vector<Vec3> exchangeProcNeighbourCellCentre(const Executor& exec, const UnstructuredMesh& mesh)
{
    const localIdx nProcFaces = mesh.nProcBoundaryFaces();
    if (nProcFaces == 0) return Vector<Vec3>(exec, 0, zero<Vec3>());

    const auto& bMesh = mesh.boundaryMesh();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();

    // Gather the owner-cell centre of each processor face on the device, so that only
    // the nProcFaces Vec3s actually exchanged reach the host.
    Vector<Vec3> ownCentreDev(exec, static_cast<sizeType>(nProcFaces), zero<Vec3>());
    {
        auto ownView = ownCentreDev.view();
        const auto cellCenters = mesh.cellCenters().view();
        const auto bFaceOwners = bMesh.faceOwners().view();
        parallelFor(
            exec,
            {0, nProcFaces},
            NEON_LAMBDA(const localIdx i) {
                ownView[i] = cellCenters[bFaceOwners[nBoundaryFaces + i]];
            },
            "basicGeometricScheme::exchangeProcNeighbourCellCentreOwner"
        );
    }

    auto ownH = ownCentreDev.copyToHost();
    const auto ownHView = ownH.view();
    // The face centre travels with the cell centre: a processor face that is half of a
    // translational periodic pair (OpenFOAM's processorCyclic) has its two copies a period apart,
    // Cf(local) - Cf(remote), and the neighbour centre is brought next to the local face by that
    // translation. On a plain processor face the two copies coincide and nothing is added.
    const auto bFaceCentersH = bMesh.faceCenters().copyToHost();
    const auto cfHView = bFaceCentersH.view();
    // Flatten to contiguous [x, y, z] scalars of the cell and of the face centre per face.
    const localIdx nPer = 6;
    std::vector<scalar> sendBuf(static_cast<sizeType>(nPer * nProcFaces));
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        const Vec3 c = ownHView[i];
        const Vec3 cf = cfHView[nBoundaryFaces + i];
        for (localIdx d = 0; d < 3; ++d)
        {
            sendBuf[static_cast<sizeType>(nPer * i + d)] = c[static_cast<size_t>(d)];
            sendBuf[static_cast<sizeType>(nPer * i + 3 + d)] = cf[static_cast<size_t>(d)];
        }
    }
    std::vector<scalar> recvBuf(static_cast<sizeType>(nPer * nProcFaces), scalar(0));

    const auto ranges = collectProcPatchRanges(mesh);
    std::vector<MPI_Request> requests(2 * ranges.size(), MPI_REQUEST_NULL);
    mpi::Environment mpiEnv;
    for (sizeType p = 0; p < ranges.size(); ++p)
    {
        const auto [rangeStart, rangeEnd] = ranges[p];
        const localIdx patchOff = nPer * (rangeStart - nBoundaryFaces);
        const auto neighborRank = static_cast<mpi_label_t>(bMesh.neighbourRankForRange(ranges[p]));
        const auto count = static_cast<mpi_label_t>(nPer * (rangeEnd - rangeStart));
        mpi::isend<scalar>(
            sendBuf.data() + patchOff,
            count,
            neighborRank,
            PROC_NEIGHBOUR_CENTRE_TAG,
            mpiEnv.comm(),
            &requests[2 * p]
        );
        mpi::irecv<scalar>(
            recvBuf.data() + patchOff,
            count,
            neighborRank,
            PROC_NEIGHBOUR_CENTRE_TAG,
            mpiEnv.comm(),
            &requests[2 * p + 1]
        );
    }
    mpi::waitAll(requests);

    std::vector<Vec3> neiCentre(static_cast<sizeType>(nProcFaces));
    for (localIdx i = 0; i < nProcFaces; ++i)
    {
        const auto k = static_cast<sizeType>(nPer * i);
        Vec3 cn {recvBuf[k], recvBuf[k + 1], recvBuf[k + 2]};
        const Vec3 cfRemote {recvBuf[k + 3], recvBuf[k + 4], recvBuf[k + 5]};
        const Vec3 cfLocal = cfHView[nBoundaryFaces + i];
        const Vec3 shift = cfLocal - cfRemote;
        const Vec3 dOwn = cfLocal - ownHView[i];
        // a period is many cell sizes, the mismatch of two copies of one face is round-off
        if ((shift & shift) > 1e-12 * (dOwn & dOwn)) cn = cn + shift;
        neiCentre[static_cast<sizeType>(i)] = cn;
    }
    return Vector<Vec3>(exec, neiCentre);
}

} // anonymous namespace
#endif

BasicGeometryScheme::BasicGeometryScheme(const UnstructuredMesh& mesh)
    : GeometrySchemeFactory(), mesh_(mesh)
{}

void BasicGeometryScheme::updateWeights(const Executor& exec, SurfaceField<scalar>& weights)
{
    const auto owners = mesh_.faceOwners().view();
    const auto neighbors = mesh_.faceNeighbors().view();

    const auto faceCenters = mesh_.faceCenters().view();
    const auto cellCenters = mesh_.cellCenters().view();
    const auto faceNormals = mesh_.faceNormals().view();

    const auto [weightS, weightB] = views(weights.internalVector(), weights.boundaryData().value());
    const auto nInternalFaces = mesh_.nInternalFaces();
    // periodic faces: the neighbour centre as seen across the face
    const auto shift = mesh_.neighbourCentreShift().view();
    const bool shifted = mesh_.neighbourCentreShift().size() > 0;

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            // Both projections are intrinsically positive on a well-formed mesh (owner and
            // neighbour centres sit on opposite sides of the face along its normal). std::abs is
            // a deliberate robustness guard against a locally flipped/strongly-twisted face
            // yielding a negative projection and hence a nonsensical weight; the alternative
            // (failing loud) is impractical inside a device kernel.
            scalar sfdOwn =
                std::abs(faceNormals[facei] & (faceCenters[facei] - cellCenters[owners[facei]]));
            const Vec3 neiCenter = shifted ? cellCenters[neighbors[facei]] + shift[facei]
                                           : cellCenters[neighbors[facei]];
            scalar sfdNei = std::abs(faceNormals[facei] & (neiCenter - faceCenters[facei]));

            if (std::abs(sfdOwn + sfdNei) > ROOTVSMALL)
            {
                weightS[facei] = sfdNei / (sfdOwn + sfdNei);
            }
            else
            {
                weightS[facei] = 0.5;
            }
        },
        "basicGeometricScheme::updateWeightsInternal"
    );

    parallelFor(
        exec,
        {0, mesh_.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bfi) { weightB[bfi] = 1.0; },
        "basicGeometricScheme::updateWeightsBoundary"
    );
#ifdef NF_WITH_MPI_SUPPORT
    // updateWeights is the first kernel GeometryScheme::update() runs, so it owns the single
    // proc-face halo exchange for the whole update: it exchanges the neighbour-owner cell centres
    // once and caches them in procNeiCellCentre_. updateNonOrthDeltaCoeffs and
    // updateNonOrthCorrectionVec3s reuse the cache, so a full geometry update performs ONE
    // exchange instead of one per kernel. The neighbour distance is derived locally from Cnei
    // (dNei = |n . (Cf - Cnei)|), so no separate scalar exchange is needed.
    procNeiCellCentre_ = exchangeProcNeighbourCellCentre(exec, mesh_);
    const auto nBoundaryFaces = mesh_.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh_.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto surfFaceCells = mesh_.boundaryMesh().faceOwners().view();
        const auto bFaceCenters = mesh_.boundaryMesh().faceCenters().view();
        const auto bFaceNormals = mesh_.boundaryMesh().faceNormals().view();
        const auto bFaceAreas = mesh_.boundaryMesh().faceAreas().view();
        const auto cneiView = procNeiCellCentre_->view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const localIdx bfi = nBoundaryFaces + procFacei;
                const Vec3 n = (1.0 / bFaceAreas[bfi]) * bFaceNormals[bfi];
                const Vec3 co = cellCenters[surfFaceCells[bfi]];
                const scalar dOwn = std::abs(n & (bFaceCenters[bfi] - co));
                const scalar dNeiF = std::abs(n & (bFaceCenters[bfi] - cneiView[procFacei]));
                const scalar sum = dOwn + dNeiF;
                weightB[bfi] = (sum > ROOTVSMALL) ? dNeiF / sum : 0.5;
            },
            "basicGeometricScheme::updateWeightsProcBoundary"
        );
    }
#endif
}

void BasicGeometryScheme::updateNonOrthDeltaCoeffs(
    const Executor& exec, SurfaceField<scalar>& nonOrthDeltaCoeffs
)
{
    const auto [owners, neighbors, surfFaceCells] =
        views(mesh_.faceOwners(), mesh_.faceNeighbors(), mesh_.boundaryMesh().faceOwners());


    // Internal faces only (post boundaryMesh dedup): mesh_.faceNormals()/faceAreas() are sized to
    // the internal-face count; boundary-face geometry comes from the boundary mesh views below.
    const auto [cellCenters, faceNormals, faceAreas] =
        views(mesh_.cellCenters(), mesh_.faceNormals(), mesh_.faceAreas());

    auto nonOrthDeltaCoeff = nonOrthDeltaCoeffs.internalVector().view();
    auto nonOrthDeltaCoeffB = nonOrthDeltaCoeffs.boundaryData().value().view();
    const auto shift = mesh_.neighbourCentreShift().view();
    const bool shifted = mesh_.neighbourCentreShift().size() > 0;

    parallelFor(
        exec,
        {0, mesh_.nInternalFaces()},
        NEON_LAMBDA(const localIdx facei) {
            Vec3 cellToCellDist = cellCenters[neighbors[facei]] - cellCenters[owners[facei]];
            if (shifted) cellToCellDist += shift[facei];
            Vec3 faceUnitNormal = 1 / faceAreas[facei] * faceNormals[facei];
            scalar orthoDist = faceUnitNormal & cellToCellDist;
            // floor with ROOTVSMALL so a degenerate (coincident-centre) face cannot
            // produce 1/0 -> inf
            nonOrthDeltaCoeff[facei] =
                1.0
                / std::max(
                    orthoDist,
                    std::max(NON_ORTH_DELTA_CLAMP * mag(cellToCellDist), scalar(ROOTVSMALL))
                );
        },
        "basicGeometricScheme::updateNonOrthDeltaCoeffsInternal"
    );

    const auto bFaceCenters = mesh_.boundaryMesh().faceCenters().view();
    const auto bFaceNormals = mesh_.boundaryMesh().faceNormals().view();
    const auto bFaceAreas = mesh_.boundaryMesh().faceAreas().view();
    parallelFor(
        exec,
        {0, mesh_.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = surfFaceCells[bfi];
            Vec3 cellToFaceDist = bFaceCenters[bfi] - cellCenters[own];
            Vec3 faceNormal = (1.0 / bFaceAreas[bfi]) * bFaceNormals[bfi];
            scalar orthoDist = faceNormal & cellToFaceDist;
            // floor with ROOTVSMALL so a degenerate face cannot produce 1/0 -> inf
            nonOrthDeltaCoeffB[bfi] =
                1.0
                / std::max(
                    orthoDist,
                    std::max(NON_ORTH_DELTA_CLAMP * mag(cellToFaceDist), scalar(ROOTVSMALL))
                );
        },
        "basicGeometricScheme::updateNonOrthDeltaCoeffsBoundary"
    );

#ifdef NF_WITH_MPI_SUPPORT
    const auto nBoundaryFaces = mesh_.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh_.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        // Reuse the neighbour centres exchanged in updateWeights (update() runs it first), so the
        // proc-face delta is the exact owner->neighbour vector across the rank boundary.
        NF_ASSERT(
            procNeiCellCentre_.has_value(),
            "procNeiCellCentre_ not exchanged; updateWeights must run before "
            "updateNonOrthDeltaCoeffs"
        );
        const auto cneiView = procNeiCellCentre_->view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const localIdx bfi = nBoundaryFaces + procFacei;
                const Vec3 n = (1.0 / bFaceAreas[bfi]) * bFaceNormals[bfi];
                const Vec3 cellToCellDist = cneiView[procFacei] - cellCenters[surfFaceCells[bfi]];
                const scalar orthoDist = n & cellToCellDist;
                // Same over-relaxed clamp as the internal/boundary faces so proc faces are not a
                // special case: floor at 0.05|d| (and ROOTVSMALL) to bound a vanishing denominator.
                nonOrthDeltaCoeffB[bfi] =
                    1.0
                    / std::max(
                        orthoDist,
                        std::max(NON_ORTH_DELTA_CLAMP * mag(cellToCellDist), scalar(ROOTVSMALL))
                    );
            },
            "basicGeometricScheme::updateNonOrthDeltaCoeffsProcBoundary"
        );
    }
#endif
}


void BasicGeometryScheme::updateNonOrthCorrectionVec3s(
    const Executor& exec,
    const SurfaceField<scalar>& nonOrthDeltaCoeffs,
    SurfaceField<Vec3>& nonOrthCorrectionVec3s
)
{
    const auto [owners, neighbors] = views(mesh_.faceOwners(), mesh_.faceNeighbors());

    const auto [cellCenters, faceNormals, faceAreas] =
        views(mesh_.cellCenters(), mesh_.faceNormals(), mesh_.faceAreas());

    const auto [corrVec, corrVecB] = views(
        nonOrthCorrectionVec3s.internalVector(), nonOrthCorrectionVec3s.boundaryData().value()
    );
    // Read the precomputed nonOrthDeltaCoeff instead of re-deriving the
    // 1/max(n.d, 0.05|d|) formula: single source of truth, and the clamped/floored
    // coefficient is inherited automatically.
    const auto nonOrthDeltaCoeff = nonOrthDeltaCoeffs.internalVector().view();
    const auto shift = mesh_.neighbourCentreShift().view();
    const bool shifted = mesh_.neighbourCentreShift().size() > 0;

    const auto nInternalFaces = mesh_.nInternalFaces();
    const auto nBoundaryFaces = mesh_.nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            Vec3 delta = cellCenters[neighbors[facei]] - cellCenters[owners[facei]];
            if (shifted) delta += shift[facei];
            Vec3 n = (1.0 / faceAreas[facei]) * faceNormals[facei];
            corrVec[facei] = n - delta * nonOrthDeltaCoeff[facei];
        },
        "basicGeometricScheme::updateNonOrthCorrectionVec3sInternal"
    );

    // Non-processor patches are one-sided, so corrVec is zero there (the snGrad reduces to the
    // uncorrected form). Zero them explicitly so consumers may rely on the contract rather than on
    // BoundaryData's zero-init.
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { corrVecB[bfi] = zero<Vec3>(); },
        "basicGeometricScheme::updateNonOrthCorrectionVec3sBoundary"
    );

#ifdef NF_WITH_MPI_SUPPORT
    // Processor faces have a real neighbour cell across the rank boundary, so on a non-orthogonal
    // mesh the correction is non-zero there. Compute it with the same form as the
    // internal loop, using the exchanged neighbour cell centre and the precomputed processor
    // nonOrthDeltaCoeff. On an orthogonal proc face this evaluates to zero, as before.
    const auto nProcBoundaryFaces = mesh_.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        // Reuse the neighbour centres exchanged in updateWeights (update() runs it first).
        NF_ASSERT(
            procNeiCellCentre_.has_value(),
            "procNeiCellCentre_ not exchanged; updateWeights must run before "
            "updateNonOrthCorrectionVec3s"
        );
        const auto nonOrthDeltaCoeffB = nonOrthDeltaCoeffs.boundaryData().value().view();
        const auto surfFaceCells = mesh_.boundaryMesh().faceOwners().view();
        const auto [bFaceNormals, bFaceAreas] =
            views(mesh_.boundaryMesh().faceNormals(), mesh_.boundaryMesh().faceAreas());
        const auto cneiView = procNeiCellCentre_->view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const localIdx bfi = nBoundaryFaces + procFacei;
                const Vec3 n = (1.0 / bFaceAreas[bfi]) * bFaceNormals[bfi];
                const Vec3 delta = cneiView[procFacei] - cellCenters[surfFaceCells[bfi]];
                corrVecB[bfi] = n - delta * nonOrthDeltaCoeffB[bfi];
            },
            "basicGeometricScheme::updateNonOrthCorrectionVec3sProcBoundary"
        );
    }
#endif
}

} // namespace NeoN
