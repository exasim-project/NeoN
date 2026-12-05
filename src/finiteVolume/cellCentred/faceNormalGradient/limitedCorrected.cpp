// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <algorithm>
#include <cstdlib>

#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void computeLimitedCorrectedFaceNormalGrad(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    scalar limitCoeff,
    SurfaceField<ValueType>& surfaceField
)
{
    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        const UnstructuredMesh& mesh = surfaceField.mesh();
        const auto& exec = surfaceField.exec();

        // Compute cell-centred gradient via Gauss-Green
        GaussGreenGrad gradScheme(exec, mesh);
        VolumeField<Vec3> gradPhi = gradScheme.grad(volField);

        const auto [owners, neighbors, boundaryFaceOwners] =
            views(mesh.faceOwners(), mesh.faceNeighbors(), mesh.boundaryMesh().faceOwners());

        const auto
            [phif,
             phifB,
             phi,
             phiBCValue,
             nonOrthDeltaCoeffs,
             nonOrthDeltaCoeffsB,
             weights,
             corrVec] =
                views(
                    surfaceField.internalVector(),
                    surfaceField.boundaryData().value(),
                    volField.internalVector(),
                    volField.boundaryData().value(),
                    geometryScheme->nonOrthDeltaCoeffs().internalVector(),
                    geometryScheme->nonOrthDeltaCoeffs().boundaryData().value(),
                    geometryScheme->weights().internalVector(),
                    geometryScheme->nonOrthCorrectionVec3s().internalVector()
                );

        const auto gradPhiV = gradPhi.internalVector().view();

        auto nInternalFaces = mesh.nInternalFaces();
        auto nBoundaryFaces = mesh.nBoundaryFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                scalar ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                Vec3 interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                scalar corr = corrVec[facei] & interpGrad;

                // Limiter: bounds the correction relative to the orthogonal part
                scalar absCorr = std::abs(corr);
                scalar limiter =
                    (absCorr > scalar(0)) ? std::min(
                        lc * std::abs(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1)
                    )
                                          : scalar(1);

                phif[facei] = ortho + limiter * corr;
            },
            "computeLimitedCorrectedFaceNormalGradInternal"
        );

        // corrVec is zero at boundaries — boundary snGrad reduces to the uncorrected form.
        NeoN::parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                auto own = boundaryFaceOwners[bfi];
                phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
            },
            "computeLimitedCorrectedFaceNormalGradBoundary"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // Processor faces: full limited non-orthogonal correction.
        // Same form as the internal loop, with the neighbour cell gradient halo-exchanged.
        auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            // Halo-exchange the neighbour cell gradient into gradPhi's processor tail via the
            // standard field BC path (gradPhi carries processor BCs, see GaussGreenGrad::grad);
            // gradPhi.boundaryData().value() is indexed by boundary-face index.
            gradPhi.correctBoundaryConditions();
            const auto [weightsB, corrVecB, gradNeiV] = views(
                geometryScheme->weights().boundaryData().value(),
                geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
                gradPhi.boundaryData().value()
            );
            NeoN::parallelFor(
                exec,
                {0, nProcBoundaryFaces},
                NEON_LAMBDA(const localIdx procFacei) {
                    auto bcfacei = nBoundaryFaces + procFacei;
                    auto own = boundaryFaceOwners[bcfacei];
                    scalar ortho = nonOrthDeltaCoeffsB[bcfacei] * (phiBCValue[bcfacei] - phi[own]);
                    Vec3 interpGrad = weightsB[bcfacei] * gradPhiV[own]
                                    + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
                    scalar corr = corrVecB[bcfacei] & interpGrad;
                    scalar absCorr = std::abs(corr);
                    scalar limiter =
                        (absCorr > scalar(0)) ? std::min(
                            lc * std::abs(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1)
                        )
                                              : scalar(1);
                    phifB[bcfacei] = ortho + limiter * corr;
                },
                "computeLimitedCorrectedFaceNormalGradProcBoundary"
            );
        }
#endif
    }
    else if constexpr (std::is_same_v<ValueType, Vec3>)
    {
        const UnstructuredMesh& mesh = surfaceField.mesh();
        const auto& exec = surfaceField.exec();

        GaussGreenGrad gradScheme(exec, mesh);
        VolumeField<Tensor> gradPhi = gradScheme.gradTensor(volField);

        const auto [owners, neighbors, boundaryFaceOwners] =
            views(mesh.faceOwners(), mesh.faceNeighbors(), mesh.boundaryMesh().faceOwners());

        const auto
            [phif,
             phifB,
             phi,
             phiBCValue,
             nonOrthDeltaCoeffs,
             nonOrthDeltaCoeffsB,
             weights,
             corrVec] =
                views(
                    surfaceField.internalVector(),
                    surfaceField.boundaryData().value(),
                    volField.internalVector(),
                    volField.boundaryData().value(),
                    geometryScheme->nonOrthDeltaCoeffs().internalVector(),
                    geometryScheme->nonOrthDeltaCoeffs().boundaryData().value(),
                    geometryScheme->weights().internalVector(),
                    geometryScheme->nonOrthCorrectionVec3s().internalVector()
                );

        const auto gradPhiV = gradPhi.internalVector().view();

        auto nInternalFaces = mesh.nInternalFaces();
        auto nBoundaryFaces = mesh.nBoundaryFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                Vec3 ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                Tensor interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                  + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                Vec3 corr = interpGrad & corrVec[facei];

                // Limiter on the magnitudes — bounds the correction relative to the orthogonal part
                scalar absCorr = mag(corr);
                scalar limiter =
                    (absCorr > scalar(0))
                        ? std::min(lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1))
                        : scalar(1);

                phif[facei] = ortho + limiter * corr;
            },
            "computeLimitedCorrectedFaceNormalGradInternalVec3"
        );

        NeoN::parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                auto own = boundaryFaceOwners[bfi];
                phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
            },
            "computeLimitedCorrectedFaceNormalGradBoundaryVec3"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // Processor faces: full limited non-orthogonal correction, the component-wise
        // corrected snGrad. Neighbour gradient tensor halo-exchanged.
        auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            // See the scalar branch: gradPhi (Tensor) carries processor BCs, so
            // correctBoundaryConditions() halo-exchanges the neighbour cell gradient into its tail.
            gradPhi.correctBoundaryConditions();
            const auto [weightsB, corrVecB, gradNeiV] = views(
                geometryScheme->weights().boundaryData().value(),
                geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
                gradPhi.boundaryData().value()
            );
            NeoN::parallelFor(
                exec,
                {0, nProcBoundaryFaces},
                NEON_LAMBDA(const localIdx procFacei) {
                    auto bcfacei = nBoundaryFaces + procFacei;
                    auto own = boundaryFaceOwners[bcfacei];
                    Vec3 ortho = nonOrthDeltaCoeffsB[bcfacei] * (phiBCValue[bcfacei] - phi[own]);
                    Tensor interpGrad = weightsB[bcfacei] * gradPhiV[own]
                                      + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
                    Vec3 corr = interpGrad & corrVecB[bcfacei];
                    scalar absCorr = mag(corr);
                    scalar limiter =
                        (absCorr > scalar(0)) ? std::min(
                            lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1)
                        )
                                              : scalar(1);
                    phifB[bcfacei] = ortho + limiter * corr;
                },
                "computeLimitedCorrectedFaceNormalGradProcBoundaryVec3"
            );
        }
#endif
    }
}

#define NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(TYPENAME)                                         \
    template void computeLimitedCorrectedFaceNormalGrad<                                           \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, scalar, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(scalar);
NF_DECLARE_COMPUTE_LIMITED_CORRECTED_FNG(Vec3);

template<typename ValueType>
void computeLimitedCorrectionTerm(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    scalar limitCoeff,
    SurfaceField<ValueType>& corrField
)
{
    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        const UnstructuredMesh& mesh = corrField.mesh();
        const auto& exec = corrField.exec();

        GaussGreenGrad gradScheme(exec, mesh);
        VolumeField<Vec3> gradPhi = gradScheme.grad(volField);

        const auto [owners, neighbors] = views(mesh.faceOwners(), mesh.faceNeighbors());

        const auto [corrf, phi, nonOrthDeltaCoeffs, weights, corrVec] = views(
            corrField.internalVector(),
            volField.internalVector(),
            geometryScheme->nonOrthDeltaCoeffs().internalVector(),
            geometryScheme->weights().internalVector(),
            geometryScheme->nonOrthCorrectionVec3s().internalVector()
        );

        const auto gradPhiV = gradPhi.internalVector().view();
        auto nInternalFaces = mesh.nInternalFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                scalar ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                Vec3 interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                scalar corr = corrVec[facei] & interpGrad;

                scalar absCorr = std::abs(corr);
                scalar limiter =
                    (absCorr > scalar(0)) ? std::min(
                        lc * std::abs(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1)
                    )
                                          : scalar(1);

                corrf[facei] = limiter * corr;
            },
            "computeLimitedCorrectionTermInternal"
        );
        // no correction on physical boundaries, processor faces are treated like internal faces
        NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());
        const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            const auto nBoundaryFaces = mesh.nBoundaryFaces();
            gradPhi.correctBoundaryConditions();
            const auto
                [corrfB, phiBCValue, nonOrthDeltaCoeffsB, weightsB, corrVecB, gradNeiV, bOwn] =
                    views(
                        corrField.boundaryData().value(),
                        volField.boundaryData().value(),
                        geometryScheme->nonOrthDeltaCoeffs().boundaryData().value(),
                        geometryScheme->weights().boundaryData().value(),
                        geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
                        gradPhi.boundaryData().value(),
                        mesh.boundaryMesh().faceOwners()
                    );
            NeoN::parallelFor(
                exec,
                {0, nProcBoundaryFaces},
                NEON_LAMBDA(const localIdx procFacei) {
                    auto bcfacei = nBoundaryFaces + procFacei;
                    auto own = bOwn[bcfacei];
                    scalar ortho = nonOrthDeltaCoeffsB[bcfacei] * (phiBCValue[bcfacei] - phi[own]);
                    Vec3 interpGrad = weightsB[bcfacei] * gradPhiV[own]
                                    + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
                    scalar corr = corrVecB[bcfacei] & interpGrad;
                    scalar absCorr = std::abs(corr);
                    scalar limiter =
                        (absCorr > scalar(0)) ? std::min(
                            lc * std::abs(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1)
                        )
                                              : scalar(1);
                    corrfB[bcfacei] = limiter * corr;
                },
                "computeLimitedCorrectionTermProc"
            );
        }
    }
    else if constexpr (std::is_same_v<ValueType, Vec3>)
    {
        const UnstructuredMesh& mesh = corrField.mesh();
        const auto& exec = corrField.exec();

        GaussGreenGrad gradScheme(exec, mesh);
        VolumeField<Tensor> gradPhi = gradScheme.gradTensor(volField);

        const auto [owners, neighbors] = views(mesh.faceOwners(), mesh.faceNeighbors());

        const auto [corrf, phi, nonOrthDeltaCoeffs, weights, corrVec] = views(
            corrField.internalVector(),
            volField.internalVector(),
            geometryScheme->nonOrthDeltaCoeffs().internalVector(),
            geometryScheme->weights().internalVector(),
            geometryScheme->nonOrthCorrectionVec3s().internalVector()
        );

        const auto gradPhiV = gradPhi.internalVector().view();
        auto nInternalFaces = mesh.nInternalFaces();
        const scalar lc = limitCoeff;
        const scalar oneMinusLc = scalar(1) - lc;

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                Vec3 ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                Tensor interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                  + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                Vec3 corr = interpGrad & corrVec[facei];

                scalar absCorr = mag(corr);
                scalar limiter =
                    (absCorr > scalar(0))
                        ? std::min(lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1))
                        : scalar(1);

                corrf[facei] = limiter * corr;
            },
            "computeLimitedCorrectionTermInternalVec3"
        );
        // same as for scalars
        NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());
        const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            const auto nBoundaryFaces = mesh.nBoundaryFaces();
            gradPhi.correctBoundaryConditions();
            const auto
                [corrfB, phiBCValue, nonOrthDeltaCoeffsB, weightsB, corrVecB, gradNeiV, bOwn] =
                    views(
                        corrField.boundaryData().value(),
                        volField.boundaryData().value(),
                        geometryScheme->nonOrthDeltaCoeffs().boundaryData().value(),
                        geometryScheme->weights().boundaryData().value(),
                        geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
                        gradPhi.boundaryData().value(),
                        mesh.boundaryMesh().faceOwners()
                    );
            NeoN::parallelFor(
                exec,
                {0, nProcBoundaryFaces},
                NEON_LAMBDA(const localIdx procFacei) {
                    auto bcfacei = nBoundaryFaces + procFacei;
                    auto own = bOwn[bcfacei];
                    Vec3 ortho = nonOrthDeltaCoeffsB[bcfacei] * (phiBCValue[bcfacei] - phi[own]);
                    Tensor interpGrad = weightsB[bcfacei] * gradPhiV[own]
                                      + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
                    Vec3 corr = interpGrad & corrVecB[bcfacei];
                    scalar absCorr = mag(corr);
                    scalar limiter =
                        (absCorr > scalar(0)) ? std::min(
                            lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1)
                        )
                                              : scalar(1);
                    corrfB[bcfacei] = limiter * corr;
                },
                "computeLimitedCorrectionTermProcVec3"
            );
        }
    }
}

#define NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(TYPENAME)                                       \
    template void computeLimitedCorrectionTerm<                                                    \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, scalar, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(scalar);
NF_DECLARE_COMPUTE_LIMITED_CORRECTION_TERM(Vec3);

} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template class LimitedCorrected<scalar>;
template class LimitedCorrected<Vec3>;

}
