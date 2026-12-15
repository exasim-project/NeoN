// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Profiling_ScopedRegion.hpp> // IWYU pragma: keep, linearUpwind correction phase regions
#include <Kokkos_Core.hpp>
#include <memory>
#include <any>
#include <string>

#include "NeoN/finiteVolume/cellCentred/interpolation/linearUpwind.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/cellLimitedGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/traits.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoN
{
class Tensor;
namespace finiteVolume
{
namespace cellCentred
{
template<typename ValueType>
class VolumeBoundary;
} // namespace cellCentred
} // namespace finiteVolume
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

namespace
{
// OpenFOAM's VSMALL: keeps the rescaling division finite for a vanishing correction.
constexpr scalar LINEAR_UPWIND_V_SMALL = 1e-300;
} // namespace

/* @brief OpenFOAM's linearUpwindV limiter of one face correction.
**
** maxCorr is the jump from the upwind cell to the face value of central differencing,
** (1 - w)(phi_N - phi_P) for an upwind owner and w(phi_P - phi_N) for an upwind neighbour. A
** correction pointing against it is dropped; one longer than its projection on it is scaled back:
**   corr . maxCorr < 0           -> 0
**   |corr|^2 > corr . maxCorr    -> corr (corr . maxCorr)/|corr|^2
** Scalars have no direction to limit; linearUpwindV is a vector scheme.
*/
NEON_INLINE_FUNCTION
scalar limitLinearUpwindV(const scalar corr, const scalar) { return corr; }

NEON_INLINE_FUNCTION
Vec3 limitLinearUpwindV(const Vec3& corr, const Vec3& maxCorr)
{
    const scalar sfCorrs = corr & corr;
    const scalar maxCorrs = corr & maxCorr;
    if (sfCorrs > 0)
    {
        if (maxCorrs < 0)
        {
            return zero<Vec3>();
        }
        if (sfCorrs > maxCorrs)
        {
            return corr * (maxCorrs / (sfCorrs + LINEAR_UPWIND_V_SMALL));
        }
    }
    return corr;
}

/* @brief applies the linearUpwind reconstruction for every face.
**
** @tparam ValueType field value type (scalar or Vec3)
** @tparam GradType cell gradient type (Vec3 for scalar fields, Tensor for Vec3 fields)
** @param withSrcValue when true dst is the full face value (upwind value + correction); when false
**        dst holds only the gradient correction (used for the implicit deferred correction). A
**        runtime flag is used rather than a template/`if constexpr`, since nvcc forbids
**        first-capturing a variable inside an `if constexpr` block in an extended device lambda.
** @param limiterWeights central-differencing weights when linearUpwindV's directional limiter
**        applies (limitLinearUpwindV), null for plain linearUpwind
**
** For both ranks the correction is `grad & d`: with NeoN's row-major tensor convention
** (gradTensor(i,j) = d U_i / d x_j) the matrix-vector product `Tensor & Vec3` reproduces
** OpenFOAM's `(Cf - C) & gradVf`; for scalars it degenerates to the Vec3 inner product.
*/
template<typename ValueType, typename GradType>
void applyLinearUpwind(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    const VolumeField<GradType>& gradPhi,
    SurfaceField<ValueType>& dst,
    const bool withSrcValue,
    const SurfaceField<scalar>* limiterWeights
)
{
    const auto exec = dst.exec();
    const auto& mesh = dst.mesh();

    // linearUpwindV limits the correction of internal faces; without weights the view is unused.
    const bool directional = limiterWeights != nullptr;
    const auto wS = (directional ? *limiterWeights : flux).internalVector().view();
    const auto wB = (directional ? *limiterWeights : flux).boundaryData().value().view();

    auto dstS = dst.internalVector().view();
    auto dstB = dst.boundaryData().value().view();
    const auto [srcS, gradS, dOwnS, dNeiS, fluxS, fluxB, boundS] = views(
        src.internalVector(),
        gradPhi.internalVector(),
        faceDeltaOwner.internalVector(),
        faceDeltaNeighbour.internalVector(),
        flux.internalVector(),
        flux.boundaryData().value(),
        src.boundaryData().value()
    );
    const auto& bMesh = mesh.boundaryMesh();
    const auto [bFaceCentersV, bOwnerCentersV] =
        views(bMesh.faceCenters(), bMesh.ownerCellCenters());
    const auto faces = ghostFaceAddressing(mesh);

    // Processor faces: the correction of a ghost cell, grad[ghost] & (Cf - C[ghost]), is computed
    // by the neighbour rank. Each rank writes the correction of its own cell into the processor
    // slots of dst and swaps them, afterwards a slot holds the correction of its ghost cell.
    if (faces.nProcFaces > 0)
    {
        parallelFor(
            exec,
            {faces.nInternalFaces, faces.nFaces()},
            NEON_LAMBDA(const localIdx facei) {
                const auto bfi = faces.bFace(facei);
                dstB[bfi] = gradS[faces.owner(facei)] & (bFaceCentersV[bfi] - bOwnerCentersV[bfi]);
            },
            "computeLinearUpwindProcCorrectionOwner"
        );

#ifdef NF_WITH_MPI_SUPPORT
        // communicate() is asynchronous; waitAll() completes the isend/irecv and writes the
        // received neighbour values into the proc slots, replacing the local owner-side values.
        fence(exec);
        const auto nBounds = bMesh.nBoundaries();
        const auto nProcPatches = bMesh.nProcBoundaryPatches();
        for (localIdx patchi = nBounds - nProcPatches; patchi < nBounds; ++patchi)
        {
            const auto range = dst.boundaryData().range(patchi);
            const auto neighborRank = static_cast<int>(bMesh.neighbourRankForRange(range));
            dst.boundaryData().communicate(range, neighborRank);
        }
        dst.boundaryData().waitAll();
#endif
    }

    // internal and processor faces
    parallelFor(
        exec,
        {0, faces.nFaces()},
        NEON_LAMBDA(const localIdx facei) {
            // Upwind cell follows the flux direction; S_f points owner -> neighbour.
            const bool ownerUpwind = faces.flux(fluxS, fluxB, facei) >= 0;
            const auto own = faces.owner(facei);
            const auto nei = faces.neighbour(facei);
            const bool proc = faces.isProc(facei);
            ValueType corr;
            if (ownerUpwind)
            {
                const Vec3 d =
                    proc ? bFaceCentersV[faces.bFace(facei)] - bOwnerCentersV[faces.bFace(facei)]
                         : dOwnS[facei];
                corr = gradS[own] & d;
            }
            else
            {
                corr = proc ? dstB[faces.bFace(facei)] : (gradS[nei] & dNeiS[facei]);
            }
            const ValueType srcNei = faces.cell(srcS, boundS, nei);
            if (directional)
            {
                // on processor faces wB is the weight of the local cell
                const scalar w = faces.face(wS, wB, facei);
                const ValueType maxCorr =
                    ownerUpwind ? (1.0 - w) * (srcNei - srcS[own]) : w * (srcS[own] - srcNei);
                corr = limitLinearUpwindV(corr, maxCorr);
            }
            // interpolate() returns the face value, correction() only the correction
            const ValueType upwindValue = ownerUpwind ? srcS[own] : srcNei;
            faces.face(dstS, dstB, facei) = withSrcValue ? (upwindValue + corr) : corr;
        },
        "computeLinearUpwindInternal"
    );

    // Physical (non-coupled) boundary faces take the patch value with no correction, matching
    // OpenFOAM's linearUpwind which only corrects coupled patches; the correction-only path is
    // zero.
    parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            dstB[bfi] = withSrcValue ? boundS[bfi] : zero<ValueType>();
        },
        "computeLinearUpwindBoundary"
    );
}

namespace
{
// Mesh-cached cell-limited gradient operator for the linearUpwindV deferred correction. The
// operator is a function of the MESH only -- the GaussGreenGrad factory build, the GeometryScheme,
// and the cell-to-face stencil (CellToFaceStencil::computeInternalStencil) -- yet constructing it
// inside the per-assemble correction rebuilt all of that on every timestep, which the profiler
// attributed as luw.gradOpCtor (~90% of the momentum-assembly cost). Cache it in the per-mesh
// stencil DB, exactly like GeometryScheme::readOrCreate, so it is built once and reused for every
// linearUpwindV correction on that mesh across all timesteps. The fixed scheme tokens (Gauss
// linear, k=1) are the linearUpwindV reconstruction; the operator only reads mesh geometry, so one
// instance serves any Vec3 field on the mesh.
std::shared_ptr<CellLimitedGrad>
linearUpwindLimitedGrad(const Executor& exec, const UnstructuredMesh& mesh)
{
    auto& db = mesh.stencilDB();
    const std::string key = "linearUpwindV::CellLimitedGrad";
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

template<typename ValueType>
void computeLinearUpwind(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    SurfaceField<ValueType>& dst,
    const bool withSrcValue,
    const bool cellLimitedGradient,
    const SurfaceField<scalar>* limiterWeights
)
{
    using GradType = typename detail::LinearUpwindGradType<ValueType>::type;

    const auto exec = src.exec();
    const auto& mesh = src.mesh();

    if constexpr (std::is_same_v<ValueType, scalar>)
    {
        // grad(scalar) -> Vec3. Cell limiting is a vector-field concept (linearUpwindV); the scalar
        // path always uses the unlimited Gauss-Green gradient.
        GaussGreenGrad gradOp(exec, mesh);
        const VolumeField<GradType> gradPhi = gradOp.grad(src);
        applyLinearUpwind<ValueType, GradType>(
            src,
            flux,
            faceDeltaOwner,
            faceDeltaNeighbour,
            gradPhi,
            dst,
            withSrcValue,
            limiterWeights
        );
    }
    else
    {
        // grad(Vec3) -> Tensor. linearUpwindV reconstructs from the cell-limited gradient (minmod,
        // k=1) so the extrapolated face value cannot exceed the neighbour cell-value range — this
        // is what bounds the convection on skewed/refined meshes. Plain linearUpwind uses the
        // unlimited Gauss-Green gradient.
        if (cellLimitedGradient)
        {
            // This deferred correction is the dominant momentum-assembly cost, so each phase
            // carries a profiling region (a no-op unless a Kokkos profiling tool is attached):
            // allocating + zeroing the Tensor gradient field, obtaining the operator, computing
            // the cell-limited gradient, and applying the face correction.
            Kokkos::Profiling::pushRegion("luw.gradAlloc");
            auto calcBC = createCalculatedProcBCs<VolumeBoundary<Tensor>>(mesh);
            VolumeField<GradType> gradPhi(exec, "gradULimited", mesh, calcBC);
            fill(gradPhi.internalVector(), zero<GradType>());
            Kokkos::Profiling::popRegion();

            // Reuse the mesh-cached operator instead of rebuilding it every assemble. First call
            // on a mesh builds + caches it; the rest are a DB lookup.
            Kokkos::Profiling::pushRegion("luw.gradOpCtor");
            auto limitedGrad = linearUpwindLimitedGrad(exec, mesh);
            Kokkos::Profiling::popRegion();

            {
                Kokkos::Profiling::ScopedRegion region("luw.gradCompute");
                limitedGrad->gradTensor(src, gradPhi, dsl::Coeff {});
            }
            {
                Kokkos::Profiling::ScopedRegion region("luw.applyCorr");
                applyLinearUpwind<ValueType, GradType>(
                    src,
                    flux,
                    faceDeltaOwner,
                    faceDeltaNeighbour,
                    gradPhi,
                    dst,
                    withSrcValue,
                    limiterWeights
                );
            }
        }
        else
        {
            GaussGreenGrad gradOp(exec, mesh);
            const VolumeField<GradType> gradPhi = gradOp.gradTensor(src);
            applyLinearUpwind<ValueType, GradType>(
                src,
                flux,
                faceDeltaOwner,
                faceDeltaNeighbour,
                gradPhi,
                dst,
                withSrcValue,
                limiterWeights
            );
        }
    }
}

template<typename ValueType>
void computeLinearUpwindInterpolation(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    SurfaceField<ValueType>& dst,
    const bool cellLimitedGradient,
    const SurfaceField<scalar>* limiterWeights
)
{
    computeLinearUpwind<ValueType>(
        src,
        flux,
        faceDeltaOwner,
        faceDeltaNeighbour,
        dst,
        true,
        cellLimitedGradient,
        limiterWeights
    );
}

template<typename ValueType>
void computeLinearUpwindCorrection(
    const VolumeField<ValueType>& src,
    const SurfaceField<scalar>& flux,
    const SurfaceField<Vec3>& faceDeltaOwner,
    const SurfaceField<Vec3>& faceDeltaNeighbour,
    SurfaceField<ValueType>& dst,
    const bool cellLimitedGradient,
    const SurfaceField<scalar>* limiterWeights
)
{
    computeLinearUpwind<ValueType>(
        src,
        flux,
        faceDeltaOwner,
        faceDeltaNeighbour,
        dst,
        false,
        cellLimitedGradient,
        limiterWeights
    );
}

// clang-format off
#define NF_DECLARE_COMPUTE_IMP_LINUPW_INT(TYPENAME)                                                \
    template void computeLinearUpwindInterpolation<TYPENAME>(                                      \
        const VolumeField<TYPENAME>&,                                                              \
        const SurfaceField<scalar>&,                                                               \
        const SurfaceField<Vec3>&,                                                                 \
        const SurfaceField<Vec3>&,                                                                 \
        SurfaceField<TYPENAME>&,                                                                   \
        const bool,                                                                                \
        const SurfaceField<scalar>*                                                                \
    );                                                                                             \
    template void computeLinearUpwindCorrection<TYPENAME>(                                         \
        const VolumeField<TYPENAME>&,                                                              \
        const SurfaceField<scalar>&,                                                               \
        const SurfaceField<Vec3>&,                                                                 \
        const SurfaceField<Vec3>&,                                                                 \
        SurfaceField<TYPENAME>&,                                                                   \
        const bool,                                                                                \
        const SurfaceField<scalar>*                                                                \
    )
// clang-format on

NF_DECLARE_COMPUTE_IMP_LINUPW_INT(scalar);
NF_DECLARE_COMPUTE_IMP_LINUPW_INT(Vec3);

} // namespace NeoN::finiteVolume::cellCentred

namespace NeoN
{

template class fvcc::LinearUpwind<scalar>;
template class fvcc::LinearUpwind<Vec3>;
template class fvcc::LinearUpwind<Vec3, true>;

}
