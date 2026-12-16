// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <memory>
#include <algorithm>
#include <cstdlib>
#include <type_traits>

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

/* @brief limiter that bounds the correction relative to the orthogonal part, on magnitudes */
template<typename ValueType>
NEON_INLINE_FUNCTION scalar correctionLimiter(
    const ValueType& ortho, const ValueType& corr, const scalar lc, const scalar oneMinusLc
)
{
    const scalar absCorr = mag(corr);
    return (absCorr > scalar(0))
             ? std::min(lc * mag(ortho) / (oneMinusLc * absCorr + ROOTVSMALL), scalar(1))
             : scalar(1);
}

} // namespace

template<typename ValueType>
void computeLimitedCorrectedFaceNormalGrad(
    const VolumeField<ValueType>& volField,
    const std::shared_ptr<GeometryScheme> geometryScheme,
    scalar limitCoeff,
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
    const scalar lc = limitCoeff;
    const scalar oneMinusLc = scalar(1) - lc;

    // Internal and processor faces, a ghost cell takes the halo value and cell gradient of its
    // processor face.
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
            const ValueType corr = interpGrad & faces.face(corrVec, corrVecB, facei);
            faces.face(phif, phifB, facei) =
                ortho + correctionLimiter(ortho, corr, lc, oneMinusLc) * corr;
        },
        "computeLimitedCorrectedFaceNormalGradInternal"
    );

    // corrVec is zero at boundaries — boundary snGrad reduces to the uncorrected form.
    NeoN::parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            phifB[bfi] = nonOrthDeltaCoeffsB[bfi] * (phiBCValue[bfi] - phi[own]);
        },
        "computeLimitedCorrectedFaceNormalGradBoundary"
    );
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
    using GradType = CellGradientType<ValueType>;
    const UnstructuredMesh& mesh = corrField.mesh();
    const auto& exec = corrField.exec();
    const auto faces = ghostFaceAddressing(mesh);

    VolumeField<GradType> gradPhi = cellGradient(volField);
    if (faces.nProcFaces > 0) gradPhi.correctBoundaryConditions();
    const auto gradHalo = ghostValues(gradPhi.boundaryData(), faces);
    const auto phiHalo = ghostValues(volField.boundaryData(), faces);

    // no correction on physical boundaries, processor faces are treated like internal faces
    NeoN::fill(corrField.boundaryData().value(), zero<ValueType>());

    const auto [corrf, corrfB, phi, nonOrthDeltaCoeffs, nonOrthDeltaCoeffsB] = views(
        corrField.internalVector(),
        corrField.boundaryData().value(),
        volField.internalVector(),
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
    const scalar lc = limitCoeff;
    const scalar oneMinusLc = scalar(1) - lc;

    // internal and processor faces, as in computeLimitedCorrectedFaceNormalGrad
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
            const ValueType corr = interpGrad & faces.face(corrVec, corrVecB, facei);
            faces.face(corrf, corrfB, facei) =
                correctionLimiter(ortho, corr, lc, oneMinusLc) * corr;
        },
        "computeLimitedCorrectionTermInternal"
    );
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
