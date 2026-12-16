// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/surfaceIntegrate.hpp"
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
    auto nCells = v.size();
    const auto nBoundaryFaces = boundaryFaceOwners.size();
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

    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            atomic(res[own]) += bFlux[bfi];
        },
        "surfaceIntegrateBoundaryFaces"
    );

    // the processor faces behind the internal faces, if flux holds them, after the boundary
    // faces as OpenFOAM's processor patches follow the others; their neighbour is a ghost cell
    parallelFor(
        exec,
        {nInternalFaces, static_cast<localIdx>(flux.size())},
        NEON_LAMBDA(const localIdx i) { Kokkos::atomic_add(&res[internalFaceOwners[i]], flux[i]); },
        "surfaceIntegrateProcessorFaces"
    );

    parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx celli) { res[celli] *= operatorScaling[celli] / v[celli]; },
        "surfaceIntegrateInternalCells"
    );
}

#define NF_DECLARE_COMPUTE_IMP_INT(TYPENAME)                                                       \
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
