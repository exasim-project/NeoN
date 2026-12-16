// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdlib>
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

namespace NeoN::finiteVolume::cellCentred
{

// Over-relaxed non-orthogonal correction clamp factor: bounds nonOrthDeltaCoeffs
// away from a vanishing denominator on highly skewed faces.
// 0.05 is the conventional over-relaxed non-orthogonal clamp value.
constexpr scalar NON_ORTH_DELTA_CLAMP = 0.05;

BasicGeometryScheme::BasicGeometryScheme(const UnstructuredMesh& mesh)
    : GeometrySchemeFactory(), mesh_(mesh)
{}

void BasicGeometryScheme::updateWeights(const Executor& exec, SurfaceField<scalar>& weights)
{
    // updateWeights is the first kernel GeometryScheme::update() runs, so it exchanges the ghost
    // cell centres once for the whole update; the other kernels reuse them.
    cellCentres_ = cellCentresWithGhosts(mesh_);
    const auto owners = mesh_.faceOwners().view();
    const auto neighbors = mesh_.faceNeighbors().view();

    const auto faceCenters = mesh_.faceCenters().view();
    const auto cellCenters = cellCentres_->view();
    const auto faceNormals = mesh_.faceNormals().view();

    const auto [weightS, weightB] = views(weights.internalVector(), weights.boundaryData().value());
    const auto nFaces = mesh_.nInternalFaces() + mesh_.nProcFaces();

    // internal and processor faces, the neighbour of a processor face is a ghost cell
    parallelFor(
        exec,
        {0, nFaces},
        NEON_LAMBDA(const localIdx facei) {
            // Both projections are intrinsically positive on a well-formed mesh (owner and
            // neighbour centres sit on opposite sides of the face along its normal). std::abs is
            // a deliberate robustness guard against a locally flipped/strongly-twisted face
            // yielding a negative projection and hence a nonsensical weight; the alternative
            // (failing loud) is impractical inside a device kernel.
            scalar sfdOwn =
                std::abs(faceNormals[facei] & (faceCenters[facei] - cellCenters[owners[facei]]));
            scalar sfdNei =
                std::abs(faceNormals[facei] & (cellCenters[neighbors[facei]] - faceCenters[facei]));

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
}

void BasicGeometryScheme::updateNonOrthDeltaCoeffs(
    const Executor& exec, SurfaceField<scalar>& nonOrthDeltaCoeffs
)
{
    NF_ASSERT(
        cellCentres_.has_value(),
        "cell centres not exchanged; updateWeights must run before updateNonOrthDeltaCoeffs"
    );
    const auto [owners, neighbors, surfFaceCells] =
        views(mesh_.faceOwners(), mesh_.faceNeighbors(), mesh_.boundaryMesh().faceOwners());

    // Internal and processor faces; physical boundary-face geometry comes from the boundary mesh
    // views below.
    const auto [faceNormals, faceAreas] = views(mesh_.faceNormals(), mesh_.faceAreas());
    const auto cellCenters = cellCentres_->view();

    auto nonOrthDeltaCoeff = nonOrthDeltaCoeffs.internalVector().view();
    auto nonOrthDeltaCoeffB = nonOrthDeltaCoeffs.boundaryData().value().view();

    parallelFor(
        exec,
        {0, mesh_.nInternalFaces() + mesh_.nProcFaces()},
        NEON_LAMBDA(const localIdx facei) {
            Vec3 cellToCellDist = cellCenters[neighbors[facei]] - cellCenters[owners[facei]];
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
}


void BasicGeometryScheme::updateNonOrthCorrectionVec3s(
    const Executor& exec,
    const SurfaceField<scalar>& nonOrthDeltaCoeffs,
    SurfaceField<Vec3>& nonOrthCorrectionVec3s
)
{
    NF_ASSERT(
        cellCentres_.has_value(),
        "cell centres not exchanged; updateWeights must run before updateNonOrthCorrectionVec3s"
    );
    const auto [owners, neighbors] = views(mesh_.faceOwners(), mesh_.faceNeighbors());

    const auto [faceNormals, faceAreas] = views(mesh_.faceNormals(), mesh_.faceAreas());
    const auto cellCenters = cellCentres_->view();

    const auto [corrVec, corrVecB] = views(
        nonOrthCorrectionVec3s.internalVector(), nonOrthCorrectionVec3s.boundaryData().value()
    );
    // Read the precomputed nonOrthDeltaCoeff instead of re-deriving the
    // 1/max(n.d, 0.05|d|) formula: single source of truth, and the clamped/floored
    // coefficient is inherited automatically.
    const auto nonOrthDeltaCoeff = nonOrthDeltaCoeffs.internalVector().view();

    // Internal and processor faces: a processor face has a real neighbour cell, the ghost cell,
    // so on a non-orthogonal mesh the correction is non-zero there.
    parallelFor(
        exec,
        {0, mesh_.nInternalFaces() + mesh_.nProcFaces()},
        NEON_LAMBDA(const localIdx facei) {
            Vec3 delta = cellCenters[neighbors[facei]] - cellCenters[owners[facei]];
            Vec3 n = (1.0 / faceAreas[facei]) * faceNormals[facei];
            corrVec[facei] = n - delta * nonOrthDeltaCoeff[facei];
        },
        "basicGeometricScheme::updateNonOrthCorrectionVec3sInternal"
    );

    // Physical patches are one-sided, so corrVec is zero there (the snGrad reduces to the
    // uncorrected form). Zero them explicitly so consumers may rely on the contract rather than on
    // BoundaryData's zero-init.
    parallelFor(
        exec,
        {0, mesh_.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bfi) { corrVecB[bfi] = zero<Vec3>(); },
        "basicGeometricScheme::updateNonOrthCorrectionVec3sBoundary"
    );
}

} // namespace NeoN
