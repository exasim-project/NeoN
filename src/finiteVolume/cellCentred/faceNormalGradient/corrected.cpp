// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>

#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/corrected.hpp"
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
void computeCorrectedFaceNormalGrad(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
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

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                scalar ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                Vec3 interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                phif[facei] = ortho + (interpGrad & corrVec[facei]);
            },
            "computeCorrectedFaceNormalGradInternal"
        );

        // corrVec is zero at boundaries — boundary snGrad reduces to the uncorrected form.
        NeoN::parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                auto own = boundaryFaceOwners[bfi];
                phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
            },
            "computeCorrectedFaceNormalGradBoundary"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // Processor faces: full non-orthogonal correction,
        //   snGrad = nonOrthDeltaCoeffs*(phiNei - phiOwn) + corrVec . interpolate(grad).
        // The interpolated cell gradient needs the neighbour cell gradient across the rank
        // boundary, which is halo-exchanged here.
        auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
        if (nProcBoundaryFaces > 0)
        {
            // Halo-exchange the neighbour cell gradient into gradPhi's processor tail via the
            // standard field BC path: gradPhi carries processor BCs on coupled patches (see
            // GaussGreenGrad::grad), so correctBoundaryConditions() seeds the owner gradient and
            // exchanges it, leaving the neighbour cell gradient in gradPhi.boundaryData().value()
            // (indexed by boundary-face index). Replaces the bespoke exchangeProcNeighbourGradient.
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
                    phifB[bcfacei] = ortho + (interpGrad & corrVecB[bcfacei]);
                },
                "computeCorrectedFaceNormalGradProcBoundary"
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

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                Vec3 ortho =
                    nonOrthDeltaCoeffs[facei] * (phi[neighbors[facei]] - phi[owners[facei]]);
                Tensor interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                  + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                phif[facei] = ortho + (interpGrad & corrVec[facei]);
            },
            "computeCorrectedFaceNormalGradInternalVec3"
        );

        NeoN::parallelFor(
            exec,
            {0, nBoundaryFaces},
            NEON_LAMBDA(const localIdx bfi) {
                auto own = boundaryFaceOwners[bfi];
                phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
            },
            "computeCorrectedFaceNormalGradBoundaryVec3"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // Processor faces: full non-orthogonal correction, the component-wise
        // corrected snGrad. interpGrad is the interpolated cell gradient tensor;
        // the neighbour gradient is halo-exchanged. (interpGrad & corrVec) is a Vec3.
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
                    phifB[bcfacei] = ortho + (interpGrad & corrVecB[bcfacei]);
                },
                "computeCorrectedFaceNormalGradProcBoundaryVec3"
            );
        }
#endif
    }
}

/* @brief non-orthogonal correction term on the processor faces
**
** the neighbour cell gradient comes from the halo exchange in gradPhi.correctBoundaryConditions()
*/
template<typename ValueType, typename GradType>
void computeCorrectionTermProc(
    const UnstructuredMesh& mesh,
    const std::shared_ptr<GeometryScheme>& geometryScheme,
    VolumeField<GradType>& gradPhi,
    SurfaceField<ValueType>& corrField
)
{
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces == 0) return;
    const auto nBoundaryFaces = mesh.nBoundaryFaces();

    gradPhi.correctBoundaryConditions();
    const auto [corrfB, weightsB, corrVecB, gradPhiV, gradNeiV, boundaryFaceOwners] = views(
        corrField.boundaryData().value(),
        geometryScheme->weights().boundaryData().value(),
        geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
        gradPhi.internalVector(),
        gradPhi.boundaryData().value(),
        mesh.boundaryMesh().faceOwners()
    );
    NeoN::parallelFor(
        corrField.exec(),
        {0, nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx procFacei) {
            const auto bcfacei = nBoundaryFaces + procFacei;
            const GradType interpGrad = weightsB[bcfacei] * gradPhiV[boundaryFaceOwners[bcfacei]]
                                      + (scalar(1) - weightsB[bcfacei]) * gradNeiV[bcfacei];
            corrfB[bcfacei] = interpGrad & corrVecB[bcfacei];
        },
        "computeCorrectionTermProc"
    );
}

template<typename ValueType>
void computeCorrectionTerm(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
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

        const auto [corrf, weights, corrVec] = views(
            corrField.internalVector(),
            geometryScheme->weights().internalVector(),
            geometryScheme->nonOrthCorrectionVec3s().internalVector()
        );

        const auto gradPhiV = gradPhi.internalVector().view();
        auto nInternalFaces = mesh.nInternalFaces();

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                Vec3 interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                corrf[facei] = corrVec[facei] & interpGrad;
            },
            "computeCorrectionTermInternal"
        );
        // no correction on physical boundaries, processor faces are treated like internal faces
        NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());
        computeCorrectionTermProc(mesh, geometryScheme, gradPhi, corrField);
    }
    else if constexpr (std::is_same_v<ValueType, Vec3>)
    {
        const UnstructuredMesh& mesh = corrField.mesh();
        const auto& exec = corrField.exec();

        GaussGreenGrad gradScheme(exec, mesh);
        VolumeField<Tensor> gradPhi = gradScheme.gradTensor(volField);

        const auto [owners, neighbors] = views(mesh.faceOwners(), mesh.faceNeighbors());

        const auto [corrf, weights, corrVec] = views(
            corrField.internalVector(),
            geometryScheme->weights().internalVector(),
            geometryScheme->nonOrthCorrectionVec3s().internalVector()
        );

        const auto gradPhiV = gradPhi.internalVector().view();
        auto nInternalFaces = mesh.nInternalFaces();

        NeoN::parallelFor(
            exec,
            {0, nInternalFaces},
            NEON_LAMBDA(const localIdx facei) {
                Tensor interpGrad = weights[facei] * gradPhiV[owners[facei]]
                                  + (scalar(1) - weights[facei]) * gradPhiV[neighbors[facei]];
                corrf[facei] = interpGrad & corrVec[facei];
            },
            "computeCorrectionTermInternalVec3"
        );
        // same as for scalars
        NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());
        computeCorrectionTermProc(mesh, geometryScheme, gradPhi, corrField);
    }
}

#define NF_DECLARE_COMPUTE_CORRECTED_FNG(TYPENAME)                                                 \
    template void computeCorrectedFaceNormalGrad<                                                  \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_CORRECTED_FNG(scalar);
NF_DECLARE_COMPUTE_CORRECTED_FNG(Vec3);

#define NF_DECLARE_COMPUTE_CORRECTION_TERM(TYPENAME)                                               \
    template void computeCorrectionTerm<                                                           \
        TYPENAME>(const VolumeField<TYPENAME>&, const std::shared_ptr<GeometryScheme>, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_CORRECTION_TERM(scalar);
NF_DECLARE_COMPUTE_CORRECTION_TERM(Vec3);

} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template class Corrected<scalar>;
template class Corrected<Vec3>;

}
