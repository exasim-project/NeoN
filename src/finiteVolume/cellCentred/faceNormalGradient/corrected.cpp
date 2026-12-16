// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <type_traits>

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
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

namespace
{

/* @brief cell gradient of the field, a Vec3 for scalars and a Tensor for vectors
**
** GaussGreenGrad gives it processor BCs, so correctBoundaryConditions() halo-exchanges the
** neighbour cell gradient into the processor slots, where GhostFaceAddressing::cell reads it.
*/
VolumeField<Vec3> cellGradient(const VolumeField<scalar>& field)
{
    return GaussGreenGrad(field.exec(), field.mesh()).grad(field);
}

VolumeField<Tensor> cellGradient(const VolumeField<Vec3>& field)
{
    return GaussGreenGrad(field.exec(), field.mesh()).gradTensor(field);
}

template<typename ValueType>
using CellGradientType = std::conditional_t<std::is_same_v<ValueType, scalar>, Vec3, Tensor>;

} // namespace

template<typename ValueType>
void computeCorrectedFaceNormalGrad(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    SurfaceField<ValueType>& surfaceField
)
{
    using GradType = CellGradientType<ValueType>;
    const UnstructuredMesh& mesh = surfaceField.mesh();
    const auto& exec = surfaceField.exec();
    const auto faces = ghostFaceAddressing(mesh);

    VolumeField<GradType> gradPhi = cellGradient(volField);
    if (faces.nProcFaces > 0) gradPhi.correctBoundaryConditions();
    const auto gradHalo = ghostValues(gradPhi.boundaryData(), faces);
    const auto phiHalo = ghostValues(volField.boundaryData(), faces);

    const auto boundaryFaceOwners = mesh.boundaryMesh().faceOwners().view();
    const auto [phif, phifB, phi, phiBCValue, nonOrthDeltaCoeffs, nonOrthDeltaCoeffsB] = views(
        surfaceField.internalVector(),
        surfaceField.boundaryData().value(),
        volField.internalVector(),
        volField.boundaryData().value(),
        geometryScheme->nonOrthDeltaCoeffs().internalVector(),
        geometryScheme->nonOrthDeltaCoeffs().boundaryData().value()
    );
    const auto [weights, weightsB, corrVec, corrVecB, gradPhiV] = views(
        geometryScheme->weights().internalVector(),
        geometryScheme->weights().boundaryData().value(),
        geometryScheme->nonOrthCorrectionVec3s().internalVector(),
        geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
        gradPhi.internalVector()
    );

    // Internal and processor faces, full non-orthogonal correction:
    //   snGrad = nonOrthDeltaCoeffs*(phiNei - phiOwn) + corrVec . interpolate(grad)
    // A ghost cell takes the halo value and cell gradient of its processor face.
    NeoN::parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const auto own = faces.owner(facei);
            const auto nei = faces.neighbour(facei);
            const scalar w = faces.face(weights, weightsB, facei);
            const ValueType ortho = faces.face(nonOrthDeltaCoeffs, nonOrthDeltaCoeffsB, facei)
                                  * (faces.cell(phi, phiHalo, nei) - phi[own]);
            const GradType interpGrad =
                w * gradPhiV[own] + (scalar(1) - w) * faces.cell(gradPhiV, gradHalo, nei);
            faces.face(phif, phifB, facei) =
                ortho + (interpGrad & faces.face(corrVec, corrVecB, facei));
        },
        "computeCorrectedFaceNormalGradInternal"
    );

    // corrVec is zero at boundaries — boundary snGrad reduces to the uncorrected form.
    NeoN::parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
        },
        "computeCorrectedFaceNormalGradBoundary"
    );
}

template<typename ValueType>
void computeCorrectionTerm(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    SurfaceField<ValueType>& corrField
)
{
    using GradType = CellGradientType<ValueType>;
    const UnstructuredMesh& mesh = corrField.mesh();
    const auto& exec = corrField.exec();
    const auto faces = ghostFaceAddressing(mesh);

    VolumeField<GradType> gradPhi = cellGradient(volField);
    if (faces.nProcFaces > 0) gradPhi.correctBoundaryConditions();
    const auto gradHalo = ghostValues(gradPhi.boundaryData(), faces);

    // no correction on physical boundaries, processor faces are treated like internal faces
    NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());

    const auto [corrf, corrfB, weights, weightsB, corrVec, corrVecB, gradPhiV] = views(
        corrField.internalVector(),
        corrField.boundaryData().value(),
        geometryScheme->weights().internalVector(),
        geometryScheme->weights().boundaryData().value(),
        geometryScheme->nonOrthCorrectionVec3s().internalVector(),
        geometryScheme->nonOrthCorrectionVec3s().boundaryData().value(),
        gradPhi.internalVector()
    );

    // internal and processor faces, a ghost cell takes the cell gradient of its processor face
    NeoN::parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const scalar w = faces.face(weights, weightsB, facei);
            const GradType interpGrad =
                w * gradPhiV[faces.owner(facei)]
                + (scalar(1) - w) * faces.cell(gradPhiV, gradHalo, faces.neighbour(facei));
            faces.face(corrf, corrfB, facei) = interpGrad & faces.face(corrVec, corrVecB, facei);
        },
        "computeCorrectionTermInternal"
    );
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
