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
    const auto [boundaryFaceOwners, v] =
        views(mesh.boundaryMesh().faceOwners(), mesh.cellVolumes());
    auto nCells = v.size();
    const auto nBoundaryFaces = boundaryFaceOwners.size();

    accumulateFaceFluxes(
        exec,
        loopStrategy,
        mesh,
        res,
        NEON_LAMBDA(const localIdx i) { return flux[i]; },
        "surfaceIntegrateInternalFaces"
    );

    const auto atomic = atomicOps(exec);
    parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            atomic(res[own]) += bFlux[bfi];
        },
        "surfaceIntegrateBoundaryFaces"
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
        const UnstructuredMesh&,                                                                   \
        const LoopStrategy,                                                                        \
        View<const TYPENAME>,                                                                      \
        View<const TYPENAME>,                                                                      \
        View<TYPENAME>,                                                                            \
        const dsl::Coeff                                                                           \
    )

NF_DECLARE_COMPUTE_IMP_INT(scalar);
NF_DECLARE_COMPUTE_IMP_INT(Vec3);

// instantiate the template class
template class SurfaceIntegrate<scalar>;
template class SurfaceIntegrate<Vec3>;

};
