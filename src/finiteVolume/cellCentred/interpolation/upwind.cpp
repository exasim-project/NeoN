// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/interpolation/upwind.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"

namespace NeoN
{
namespace finiteVolume
{
namespace cellCentred
{
template<typename ValueType>
class VolumeField;
} // namespace cellCentred
} // namespace finiteVolume
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

template<typename ValueType>
void computeUpwindInterpolation(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<scalar>& weights,
    SurfaceField<ValueType>& dst
)
{
    const auto exec = dst.exec();
    auto dstI = dst.internalVector().view();
    auto dstB = dst.boundaryData().value().view();
    const auto [srcS, weightB, boundS, fluxS] = views(
        src.internalVector(),
        weights.boundaryData().value(),
        src.boundaryData().value(),
        flux.internalVector()
    );
    const auto faces = ghostFaceAddressing(dst.mesh());
    requireGhostCells(src, faces);

    // internal and processor faces, the ghost cell is upwind if the flux points into the owner
    parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            dstI[facei] =
                fluxS[facei] >= 0 ? srcS[faces.owner(facei)] : srcS[faces.neighbour(facei)];
        },
        "computeUpwindInterpolationInternal"
    );

    parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { dstB[bfi] = weightB[bfi] * boundS[bfi]; },
        "computeUpwindInterpolationBoundary"
    );
}


template<typename ValueType>
void computeUpwindInterpolationWeights(
    const SurfaceField<scalar>& flux,
    const VolumeField<ValueType>& src,
    SurfaceField<scalar>& weights
)
{
    const auto exec = src.exec();
    const auto [weightS, weightB, fluxS] =
        views(weights.internalVector(), weights.boundaryData().value(), flux.internalVector());
    const auto nFaces = src.mesh().nInternalFaces() + src.mesh().nProcFaces();
    auto nBoundaryFaces = src.mesh().nBoundaryFaces();

    // internal and processor faces
    parallelFor(
        exec,
        {0, nFaces},
        NEON_LAMBDA(const localIdx facei) { weightS[facei] = fluxS[facei] >= 0 ? 1 : 0; },
        "computeUpwindWeightsInternal"
    );

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { weightB[bfi] = 1.0; },
        "computeUpwindWeightsBoundary"
    );
}

#define NF_DECLARE_COMPUTE_IMP_UPW_INT(TYPENAME)                                                   \
    template void computeUpwindInterpolation<                                                      \
        TYPENAME>(const VolumeField<TYPENAME>&, const SurfaceField<scalar>&, const SurfaceField<scalar>&, SurfaceField<TYPENAME>&)

NF_DECLARE_COMPUTE_IMP_UPW_INT(scalar);
NF_DECLARE_COMPUTE_IMP_UPW_INT(Vec3);

#define NF_DECLARE_COMPUTE_IMP_UPW_INT_W(TYPENAME)                                                 \
    template void computeUpwindInterpolationWeights<                                               \
        TYPENAME>(const SurfaceField<scalar>&, const VolumeField<TYPENAME>&, SurfaceField<scalar>&)

NF_DECLARE_COMPUTE_IMP_UPW_INT_W(scalar);
NF_DECLARE_COMPUTE_IMP_UPW_INT_W(Vec3);

} // namespace NeoN

namespace NeoN
{

template class fvcc::Upwind<scalar>;
template class fvcc::Upwind<Vec3>;

}
