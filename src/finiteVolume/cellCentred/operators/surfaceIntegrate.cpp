// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/surfaceIntegrate.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/accumulateFaces.hpp"
#include "NeoN/core/executor/executor.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/dsl/coeff.hpp"

namespace NeoN
{
class Vec3;
} // namespace NeoN

namespace NeoN::finiteVolume::cellCentred
{

namespace
{

/* @brief adds the boundary fluxes to their owner cells, then res *= operatorScaling / V */
template<typename ValueType>
void addBoundaryAndScale(
    const Executor& exec,
    View<const label> boundaryFaceOwners,
    View<const ValueType> bFlux,
    View<const scalar> v,
    View<ValueType> res,
    const dsl::Coeff operatorScaling
)
{
    const auto atomic = atomicOps(exec);
    parallelFor(
        exec,
        {0, boundaryFaceOwners.size()},
        NEON_LAMBDA(const localIdx bfi) { atomic(res[boundaryFaceOwners[bfi]]) += bFlux[bfi]; },
        "surfaceIntegrateBoundaryFaces"
    );
    parallelFor(
        exec,
        {0, v.size()},
        NEON_LAMBDA(const localIdx celli) { res[celli] *= operatorScaling[celli] / v[celli]; },
        "surfaceIntegrateInternalCells"
    );
}

}

template<typename ValueType>
void surfaceIntegrate(
    const Executor& exec,
    const UnstructuredMesh& mesh,
    const LoopStrategy loopStrategy,
    View<const ValueType> flux,
    View<const ValueType> bFlux,
    View<ValueType> res,
    const dsl::Coeff operatorScaling
)
{
    accumulateFaceFluxes(
        exec,
        loopStrategy,
        mesh,
        res,
        NEON_LAMBDA(const localIdx i) { return flux[i]; },
        "surfaceIntegrateInternalFaces"
    );
    addBoundaryAndScale(
        exec,
        mesh.boundaryMesh().faceOwners().view(),
        bFlux,
        mesh.cellVolumes().view(),
        res,
        operatorScaling
    );
}

template<typename ValueType>
void surfaceIntegrate(
    const Executor& exec,
    localIdx nInternalFaces,
    View<const label> internalFaceNeighbors,
    View<const label> internalFaceOwners,
    View<const label> boundaryFaceOwners,
    View<const ValueType> flux,
    View<const ValueType> bFlux,
    View<const scalar> v,
    View<ValueType> res,
    const dsl::Coeff operatorScaling
)
{
    const auto atomic = atomicOps(exec);
    parallelFor(
        exec,
        {0, nInternalFaces},
        NEON_LAMBDA(const localIdx i) {
            atomic(res[internalFaceOwners[i]]) += flux[i];
            atomic(res[internalFaceNeighbors[i]]) -= flux[i];
        },
        "surfaceIntegrateInternalFaces"
    );
    addBoundaryAndScale(exec, boundaryFaceOwners, bFlux, v, res, operatorScaling);
}

#define NF_DECLARE_COMPUTE_IMP_INT(TYPENAME)                                                       \
    template void surfaceIntegrate<TYPENAME>(                                                      \
        const Executor&,                                                                           \
        const UnstructuredMesh&,                                                                   \
        const LoopStrategy,                                                                        \
        View<const TYPENAME>,                                                                      \
        View<const TYPENAME>,                                                                      \
        View<TYPENAME>,                                                                            \
        const dsl::Coeff                                                                           \
    );                                                                                             \
    template void surfaceIntegrate<TYPENAME>(                                                      \
        const Executor&,                                                                           \
        localIdx,                                                                                  \
        View<const label>,                                                                         \
        View<const label>,                                                                         \
        View<const label>,                                                                         \
        View<const TYPENAME>,                                                                      \
        View<const TYPENAME>,                                                                      \
        View<const scalar>,                                                                        \
        View<TYPENAME>,                                                                            \
        const dsl::Coeff                                                                           \
    )

NF_DECLARE_COMPUTE_IMP_INT(scalar);
NF_DECLARE_COMPUTE_IMP_INT(Vec3);

// instantiate the template class
template class SurfaceIntegrate<scalar>;
template class SurfaceIntegrate<Vec3>;

};
