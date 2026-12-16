// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "NeoN/finiteVolume/cellCentred/interpolation/limitedLinear.hpp"

#include <any>
#include <utility>

#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/cellLimitedGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN::finiteVolume::cellCentred
{

namespace
{

NEON_INLINE_FUNCTION
scalar signOf(const scalar s) { return s >= scalar(0) ? scalar(1) : scalar(-1); }

/* @brief TVD ratio r of the upwind-cell gradient to the face gradient.
 *
 * A face gradient negligible against the cell gradient carries no usable slope information, so
 * the ratio saturates at +/-2000 rather than dividing. The divisor of the regular branch is
 * floored rather than merely branch-guarded: the compiler if-converts the two branches into
 * unconditional divisions, so a zero face gradient would evaluate 0/0 and raise FE_INVALID when
 * floating-point traps are enabled, even though the quotient is discarded.
 */
NEON_INLINE_FUNCTION
scalar tvdRatio(const scalar gradf, const scalar gradcf)
{
    if (NeoN::abs(gradcf) >= scalar(1000) * NeoN::abs(gradf))
    {
        return scalar(2000) * signOf(gradcf) * signOf(gradf) - scalar(1);
    }
    // The floor keeps the magnitude away from zero but must keep gradf's SIGN: clamping a tiny
    // negative face gradient to +ROOTVSMALL would flip the sign of r and force upwind on a face
    // where both gradients agree in sign and central differencing is correct.
    const scalar denom = NeoN::abs(gradf) > ROOTVSMALL ? gradf : signOf(gradf) * ROOTVSMALL;
    return scalar(2) * (gradcf / denom) - scalar(1);
}

NEON_INLINE_FUNCTION
scalar limitedLinearLimiter(const scalar twoByk, const scalar gradf, const scalar gradcf)
{
    return Kokkos::max(Kokkos::min(twoByk * tvdRatio(gradf, gradcf), scalar(1)), scalar(0));
}

/* @brief the cell-limited (minmod, k=1) gradient operator, cached per mesh.
 *
 * Constructing one builds a cell-to-face stencil, which is far too expensive to repeat on every
 * weight evaluation, so the first call on a mesh builds and caches it and the rest are a lookup.
 */
std::shared_ptr<CellLimitedGrad>
limitedLinearLimitedGrad(const Executor& exec, const UnstructuredMesh& mesh)
{
    auto& db = mesh.stencilDB();
    const std::string key = "limitedLinear::CellLimitedGrad";
    if (!db.contains(key))
    {
        db.insert(
            key,
            std::make_shared<CellLimitedGrad>(
                exec,
                mesh,
                NeoN::TokenList(
                    {std::string("Gauss"), std::string("linear"), static_cast<scalar>(1)}
                )
            )
        );
    }
    return db.get<std::shared_ptr<CellLimitedGrad>>(key);
}

} // namespace

template<typename Limiter>
void computeTVDWeights(
    const VolumeField<scalar>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<scalar>& cdWeights,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    const Limiter limiterFunction,
    SurfaceField<scalar>& weights,
    const bool cellLimitedGradient
)
{
    const auto exec = weights.exec();
    const auto& mesh = weights.mesh();

    // correctBoundaryConditions() fills the ghost cells with the neighbour cell gradient, which the
    // limiter needs when the neighbour is upwind.
    VolumeField<Vec3> gradPhi(
        exec, "limitedLinearGrad", mesh, createCalculatedBCs<VolumeBoundary<Vec3>>(mesh)
    );
    fill(gradPhi.internalVector(), zero<Vec3>());
    fill(gradPhi.boundaryData().value(), zero<Vec3>());
    if (cellLimitedGradient)
    {
        // The limiter gradient follows the transported field's own gradient scheme; when that is
        // a cell-limited one the clipped slope yields a smaller TVD ratio, so the blend leans
        // further towards upwind than the unlimited gradient would suggest.
        limitedLinearLimitedGrad(exec, mesh)->grad(src, dsl::Coeff {}, gradPhi.internalVector());
    }
    else
    {
        GaussGreenGrad(exec, mesh).grad(src, gradPhi);
    }
    gradPhi.correctBoundaryConditions();

    auto wS = weights.internalVector().view();
    auto wB = weights.boundaryData().value().view();
    const auto [srcS, gradS, cdS, dOwnS, dNeiS, fluxS] = views(
        src.internalVector(),
        gradPhi.internalVector(),
        cdWeights.internalVector(),
        faceDeltaOwner.internalVector(),
        faceDeltaNeighbour.internalVector(),
        flux.internalVector()
    );
    const auto faces = ghostFaceAddressing(mesh);
    requireGhostCells(src, faces);
    requireGhostCells(gradPhi, faces);

    // Internal and processor faces. On a processor face the ghost cell takes the halo value and
    // gradient, and the upwind cell and the weight of the local cell follow the flux out of it.
    parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const auto own = faces.owner(facei);
            const auto nei = faces.neighbour(facei);
            // d points owner -> neighbour: (Cf - C_own) - (Cf - C_nei).
            const Vec3 d = dOwnS[facei] - dNeiS[facei];
            const scalar faceFlux = fluxS[facei];
            const scalar gradf = srcS[nei] - srcS[own];
            const scalar gradcf = d & (faceFlux > scalar(0) ? gradS[own] : gradS[nei]);
            const scalar limiter = limitedLinearLimiter(twoByk, gradf, gradcf);
            const scalar upwindW = faceFlux >= scalar(0) ? scalar(1) : scalar(0);
            wS[facei] = limiter * cdS[facei] + (scalar(1) - limiter) * upwindW;
        },
        "computeTVDWeightsInternal"
    );

    // Physical boundary faces take the patch value, as for the linear and upwind schemes.
    parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { wB[bfi] = scalar(1); },
        "computeTVDWeightsBoundary"
    );
}

#define NF_DECLARE_COMPUTE_TVD_WEIGHTS(LIMITER)                                                    \
    template void computeTVDWeights<LIMITER>(                                                      \
        const VolumeField<scalar>&,                                                                \
        const SurfaceField<scalar>&,                                                               \
        const SurfaceField<scalar>&,                                                               \
        const SurfaceField<Vec3>&,                                                                 \
        const SurfaceField<Vec3>&,                                                                 \
        LIMITER,                                                                                   \
        SurfaceField<scalar>&,                                                                     \
        bool                                                                                       \
    )

NF_DECLARE_COMPUTE_TVD_WEIGHTS(LimitedLinearLimiter);
NF_DECLARE_COMPUTE_TVD_WEIGHTS(VanLeerLimiter);

} // namespace NeoN::finiteVolume::cellCentred

namespace NeoN
{

template class fvcc::LimitedLinear<scalar>;
template class fvcc::VanLeer<scalar>;

}
