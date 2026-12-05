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
    auto dstS = dst.internalVector().view();
    auto dstB = dst.boundaryData().value().view();
    const auto [srcS, weightB, ownerS, neighS, boundS, fluxS] = views(
        src.internalVector(),
        weights.boundaryData().value(),
        dst.mesh().faceOwners(),
        dst.mesh().faceNeighbors(),
        src.boundaryData().value(),
        flux.internalVector()
    );
    auto nInternalFaces = dst.mesh().nInternalFaces();
    auto nBoundaryFaces = dst.mesh().nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) {
            if (fluxS[facei] >= 0)
            {
                dstS[facei] = srcS[ownerS[facei]];
            }
            else
            {
                dstS[facei] = srcS[neighS[facei]];
            }
        },
        "computeUpwindInterpolationInternal"
    );

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { dstB[bfi] = weightB[bfi] * boundS[bfi]; },
        "computeUpwindInterpolationBoundary"
    );

    auto nProcBoundaryFaces = dst.mesh().nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto [bfOwners, bNormalSignV] =
            views(dst.mesh().boundaryMesh().faceOwners(), dst.mesh().boundaryMesh().weights());
        const auto bFluxV = flux.boundaryData().value().view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                auto own = bfOwners[bcfacei];
                // the local cell is upwind if the flux points out of it
                const scalar outwardFlux =
                    bNormalSignV[bcfacei] > scalar(0) ? bFluxV[bcfacei] : -bFluxV[bcfacei];
                dstB[bcfacei] = outwardFlux >= 0 ? srcS[own] : boundS[bcfacei];
            },
            "computeUpwindInterpolationProcBoundary"
        );
    }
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
    auto nInternalFaces = src.mesh().nInternalFaces();
    auto nBoundaryFaces = src.mesh().nBoundaryFaces();

    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx facei) { weightS[facei] = fluxS[facei] >= 0 ? 1 : 0; },
        "computeUpwindWeightsInternal"
    );

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { weightB[bfi] = 1.0; },
        "computeUpwindWeightsBoundary"
    );

    auto nProcBoundaryFaces = src.mesh().nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto bFluxV = flux.boundaryData().value().view();
        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                auto bcfacei = nBoundaryFaces + procFacei;
                weightB[bcfacei] = bFluxV[bcfacei] >= 0 ? scalar(1) : scalar(0);
            },
            "computeUpwindWeightsProcBoundary"
        );
    }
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
