// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/corrected.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/geometryScheme.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

namespace
{

/* @brief cell gradient of the field, a Vec3 for scalars and a Tensor for vectors */
VolumeField<Vec3> cellGradient(const VolumeField<scalar>& field)
{
    return GaussGreenGrad(field.exec(), field.mesh()).grad(field);
}

VolumeField<Tensor> cellGradient(const VolumeField<Vec3>& field)
{
    return GaussGreenGrad(field.exec(), field.mesh()).gradTensor(field);
}

} // namespace

template<typename ValueType, typename Limiter>
void addNonOrthCorrection(
    const VolumeField<ValueType>& volField,
    const GeometryScheme& geometryScheme,
    const Limiter limiter,
    SurfaceField<ValueType>& surfaceField
)
{
    const auto faces = ghostFaceAddressing(surfaceField.mesh());
    auto gradField = cellGradient(volField);
    gradField.exchangeGhostCells();
    requireGhostCells(volField);

    const auto [out, phi, grad, weights, deltaCoeffs, corrVec] = views(
        surfaceField.internalVector(),
        volField.internalVector(),
        gradField.internalVector(),
        geometryScheme.weights().internalVector(),
        geometryScheme.nonOrthDeltaCoeffs().internalVector(),
        geometryScheme.nonOrthCorrectionVec3s().internalVector()
    );
    parallelFor(
        surfaceField.exec(),
        {0, faces.nInternalAndProcFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const auto own = faces.owner(facei);
            const auto nei = faces.neighbour(facei);
            const scalar w = weights[facei];
            const ValueType ortho = deltaCoeffs[facei] * (phi[nei] - phi[own]);
            const ValueType corr = (w * grad[own] + (scalar(1) - w) * grad[nei]) & corrVec[facei];
            out[facei] += limiter(ortho, corr) * corr;
        },
        "addNonOrthCorrection"
    );
}

#define NF_DECLARE_ADD_NON_ORTH_CORRECTION(TYPENAME, LIMITER)                                      \
    template void addNonOrthCorrection<                                                            \
        TYPENAME,                                                                                  \
        LIMITER>(const VolumeField<TYPENAME>&, const GeometryScheme&, LIMITER, SurfaceField<TYPENAME>&)

NF_DECLARE_ADD_NON_ORTH_CORRECTION(scalar, UnlimitedCorrection);
NF_DECLARE_ADD_NON_ORTH_CORRECTION(Vec3, UnlimitedCorrection);
NF_DECLARE_ADD_NON_ORTH_CORRECTION(scalar, LimitedCorrection);
NF_DECLARE_ADD_NON_ORTH_CORRECTION(Vec3, LimitedCorrection);

template class CorrectedScheme<scalar, UnlimitedCorrection>;
template class CorrectedScheme<Vec3, UnlimitedCorrection>;
template class CorrectedScheme<scalar, LimitedCorrection>;
template class CorrectedScheme<Vec3, LimitedCorrection>;

} // namespace NeoN::finiteVolume::cellCentred
