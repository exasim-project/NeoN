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
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/core/primitives/tensor.hpp"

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
    if (Kokkos::abs(gradcf) >= scalar(1000) * Kokkos::abs(gradf))
    {
        return scalar(2000) * signOf(gradcf) * signOf(gradf) - scalar(1);
    }
    // The floor keeps the magnitude away from zero but must keep gradf's SIGN: clamping a tiny
    // negative face gradient to +ROOTVSMALL would flip the sign of r and force upwind on a face
    // where both gradients agree in sign and central differencing is correct.
    const scalar denom = Kokkos::abs(gradf) > ROOTVSMALL ? gradf : signOf(gradf) * ROOTVSMALL;
    return scalar(2) * (gradcf / denom) - scalar(1);
}

struct ScalarTvdRatio
{
    NEON_INLINE_FUNCTION
    scalar operator()(const scalar difference, const Vec3& gradient, const Vec3& d) const
    {
        return tvdRatio(difference, d & gradient);
    }
};

struct VectorTvdRatio
{
    NEON_INLINE_FUNCTION
    scalar operator()(const Vec3& difference, const Tensor& gradient, const Vec3& d) const
    {
        // G(i,j) = dU_i/dx_j: G & d is the directional change of U.
        return tvdRatio(difference & difference, difference & (gradient & d));
    }
};

/* @brief owner-to-neighbour displacement C_nei - C_own of every processor face, cached per mesh.
 *
 * The TVD ratio needs the full centre-to-centre vector, but each rank only knows its own half,
 * delta_x = Cf - C_x, taken from the face and cell centres. With the neighbouring rank's half,
 * C_nei - C_own = delta_own - delta_nei. This is pure geometry, so the halo exchange runs once per
 * mesh and every later weight evaluation reads the cached vector.
 */
std::shared_ptr<Vector<Vec3>> procFaceDelta(const Executor& exec, const UnstructuredMesh& mesh)
{
    auto& db = mesh.stencilDB();
    const std::string key = "limitedLinear::procFaceDelta";
    if (db.contains(key))
    {
        return db.get<std::shared_ptr<Vector<Vec3>>>(key);
    }

    const auto& bMesh = mesh.boundaryMesh();
    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();

    // This field is only the transport for the exchange: its proc-face slots are filled with the
    // local delta, and communicate() replaces them with the neighbouring rank's delta.
    SurfaceField<Vec3> remoteDelta(
        exec, "limitedLinearProcDelta", mesh, createCalculatedBCs<SurfaceBoundary<Vec3>>(mesh)
    );
    auto remoteV = remoteDelta.boundaryData().value().view();
    const auto [bFaceCenters, bOwnerCenters] = views(bMesh.faceCenters(), bMesh.ownerCellCenters());

    auto delta = std::make_shared<Vector<Vec3>>(exec, nProcBoundaryFaces, zero<Vec3>());
    auto deltaV = delta->view();

    parallelFor(
        exec,
        {0, nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx procFacei) {
            const auto bcfacei = nBoundaryFaces + procFacei;
            remoteV[bcfacei] = bFaceCenters[bcfacei] - bOwnerCenters[bcfacei];
        },
        "limitedLinearProcDeltaFill"
    );

#ifdef NF_WITH_MPI_SUPPORT
    fence(exec);
    const auto nBounds = bMesh.nBoundaries();
    const auto nProcPatches = bMesh.nProcBoundaryPatches();
    for (localIdx patchi = nBounds - nProcPatches; patchi < nBounds; ++patchi)
    {
        const auto range = remoteDelta.boundaryData().range(patchi);
        const auto neighborRank = static_cast<int>(bMesh.neighbourRankForRange(range));
        remoteDelta.boundaryData().communicate(range, neighborRank);
    }
    remoteDelta.boundaryData().waitAll();
#endif

    parallelFor(
        exec,
        {0, nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx procFacei) {
            const auto bcfacei = nBoundaryFaces + procFacei;
            deltaV[procFacei] = (bFaceCenters[bcfacei] - bOwnerCenters[bcfacei]) - remoteV[bcfacei];
        },
        "limitedLinearProcDeltaCombine"
    );

    db.insert(key, delta);
    return delta;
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

template<typename ValueType, typename GradientType, typename Ratio>
void computeLimitedLinearWeightsImpl(
    const VolumeField<ValueType>& src,
    const VolumeField<GradientType>& gradPhi,
    const SurfaceField<scalar>& flux,
    const SurfaceField<scalar>& cdWeights,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    const scalar twoByk,
    SurfaceField<scalar>& weights,
    const Ratio ratio
)
{
    const auto exec = weights.exec();
    const auto& mesh = weights.mesh();

    auto wS = weights.internalVector().view();
    auto wB = weights.boundaryData().value().view();
    const auto [srcS, gradS, cdS, dOwnS, dNeiS, fluxS, ownerS, neighS] = views(
        src.internalVector(),
        gradPhi.internalVector(),
        cdWeights.internalVector(),
        faceDeltaOwner.internalVector(),
        faceDeltaNeighbour.internalVector(),
        flux.internalVector(),
        mesh.faceOwners(),
        mesh.faceNeighbors()
    );

    const auto nBoundaryFaces = mesh.nBoundaryFaces();

    parallelFor(
        exec,
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx facei) {
            const auto own = ownerS[facei];
            const auto nei = neighS[facei];
            // d points owner -> neighbour: (Cf - C_own) - (Cf - C_nei).
            const Vec3 d = dOwnS[facei] - dNeiS[facei];
            const scalar r = ratio(
                srcS[nei] - srcS[own], fluxS[facei] > scalar(0) ? gradS[own] : gradS[nei], d
            );
            const scalar limiter = Kokkos::max(Kokkos::min(twoByk * r, scalar(1)), scalar(0));
            const scalar upwindW = fluxS[facei] >= scalar(0) ? scalar(1) : scalar(0);
            wS[facei] = limiter * cdS[facei] + (scalar(1) - limiter) * upwindW;
        },
        "computeLimitedLinearWeightsInternal"
    );

    // Physical boundary faces take the patch value, as for the linear and upwind schemes.
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) { wB[bfi] = scalar(1); },
        "computeLimitedLinearWeightsBoundary"
    );

    const auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    if (nProcBoundaryFaces > 0)
    {
        const auto& bMesh = mesh.boundaryMesh();
        const auto bOwners = bMesh.faceOwners().view();
        // > 0 if the stored proc-face flux points out of the local owner
        const auto bNormalSignV = bMesh.weights().view();
        const auto bSrcV = src.boundaryData().value().view();
        const auto bGradV = gradPhi.boundaryData().value().view();
        const auto bFluxV = flux.boundaryData().value().view();
        const auto bCdV = cdWeights.boundaryData().value().view();
        // Full C_nei - C_own for the proc faces, oriented from the rank-local cell outwards.
        const auto procDelta = procFaceDelta(exec, mesh);
        const auto dProcV = procDelta->view();

        parallelFor(
            exec,
            {0, nProcBoundaryFaces},
            NEON_LAMBDA(const localIdx procFacei) {
                const auto bcfacei = nBoundaryFaces + procFacei;
                const auto own = bOwners[bcfacei];
                // the upwind cell and the weight of the local cell follow the flux out of it
                const scalar outwardFlux =
                    bNormalSignV[bcfacei] > scalar(0) ? bFluxV[bcfacei] : -bFluxV[bcfacei];
                const scalar r = ratio(
                    bSrcV[bcfacei] - srcS[own],
                    outwardFlux > scalar(0) ? gradS[own] : bGradV[bcfacei],
                    dProcV[procFacei]
                );
                const scalar limiter =
                    Kokkos::max(Kokkos::min(twoByk * r, scalar(1)), scalar(0));
                const scalar upwindW = outwardFlux >= scalar(0) ? scalar(1) : scalar(0);
                wB[bcfacei] = limiter * bCdV[bcfacei] + (scalar(1) - limiter) * upwindW;
            },
            "computeLimitedLinearWeightsProcBoundary"
        );
    }
}

} // namespace

scalar readLimitedLinearTwoByk(Input& input, const std::string& schemeName)
{
    scalar k = 0;
    if (std::holds_alternative<TokenList>(input))
    {
        auto& tokens = std::get<TokenList>(input);
        if (tokens.peekIs<scalar>())
        {
            k = tokens.next<scalar>();
        }
        else if (tokens.peekIs<label>())
        {
            k = static_cast<scalar>(tokens.next<label>());
        }
        else
        {
            NF_THROW(schemeName + " requires a numeric coefficient: '" + schemeName + " <k>'");
        }
    }
    else
    {
        const auto& dict = std::get<Dictionary>(input);
        if (!dict.contains("limitedLinearCoeff"))
        {
            NF_THROW(schemeName + " requires the dictionary entry 'limitedLinearCoeff'");
        }
        k = dict.get<scalar>("limitedLinearCoeff");
    }

    if (!(k >= scalar(0) && k <= scalar(1)))
    {
        NF_THROW(schemeName + " coefficient must be in [0, 1], got " + std::to_string(k));
    }
    return scalar(2) / Kokkos::max(k, ROOTVSMALL);
}

void computeLimitedLinearWeights(
    const VolumeField<scalar>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<scalar>& cdWeights,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    const scalar twoByk,
    SurfaceField<scalar>& weights,
    const bool cellLimitedGradient
)
{
    const auto exec = weights.exec();
    const auto& mesh = weights.mesh();

    // Processor BCs supply the neighbour gradient when that cell is upwind.
    VolumeField<Vec3> gradPhi(
        exec, "limitedLinearGrad", mesh, createCalculatedProcBCs<VolumeBoundary<Vec3>>(mesh)
    );
    fill(gradPhi.internalVector(), zero<Vec3>());
    fill(gradPhi.boundaryData().value(), zero<Vec3>());
    if (cellLimitedGradient)
    {
        limitedLinearLimitedGrad(exec, mesh)->grad(src, dsl::Coeff {}, gradPhi.internalVector());
    }
    else
    {
        GaussGreenGrad(exec, mesh).grad(src, gradPhi);
    }
    gradPhi.correctBoundaryConditions();

    computeLimitedLinearWeightsImpl(
        src,
        gradPhi,
        flux,
        cdWeights,
        faceDeltaOwner,
        faceDeltaNeighbour,
        twoByk,
        weights,
        ScalarTvdRatio {}
    );
}

void computeLimitedLinearVWeights(
    const VolumeField<Vec3>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<scalar>& cdWeights,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    const scalar twoByk,
    SurfaceField<scalar>& weights
)
{
    const auto exec = weights.exec();
    const auto& mesh = weights.mesh();

    // G(i,j) = dU_i/dx_j; VectorTvdRatio projects G & d onto the face difference.
    VolumeField<Tensor> gradPhi(
        exec, "limitedLinearVGrad", mesh, createCalculatedProcBCs<VolumeBoundary<Tensor>>(mesh)
    );
    fill(gradPhi.internalVector(), zero<Tensor>());
    fill(gradPhi.boundaryData().value(), zero<Tensor>());
    GaussGreenGrad(exec, mesh).gradTensor(src, gradPhi);
    gradPhi.correctBoundaryConditions();

    computeLimitedLinearWeightsImpl(
        src,
        gradPhi,
        flux,
        cdWeights,
        faceDeltaOwner,
        faceDeltaNeighbour,
        twoByk,
        weights,
        VectorTvdRatio {}
    );
}

} // namespace NeoN::finiteVolume::cellCentred

namespace NeoN
{

template class fvcc::LimitedLinear<scalar>;
template class fvcc::LimitedLinearV<Vec3>;

}
