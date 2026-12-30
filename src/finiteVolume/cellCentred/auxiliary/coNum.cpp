// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <Kokkos_Core.hpp>
#include <array>
#include <limits>
#include <algorithm>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>

#include "NeoN/core/atomicOps.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/accumulateFaces.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/auxiliary/coNum.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/core/primitives/label.hpp"
#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/view.hpp"
#include "NeoN/fields/boundaryData.hpp"
#include "NeoN/mesh/unstructured/boundaryMesh.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/core/mpi/operators.hpp"

namespace NeoN::finiteVolume::cellCentred
{

std::pair<scalar, scalar>
computeCoNum(const SurfaceField<scalar>& faceFlux, const scalar dt, const LoopStrategy loopStrategy)
{
    const UnstructuredMesh& mesh = faceFlux.mesh();
    const auto exec = faceFlux.exec();
    VolumeField<scalar> phi(exec, "phi", mesh, createCalculatedBCs<VolumeBoundary<scalar>>(mesh));
    fill(phi.internalVector(), 0.0);

    const auto [boundaryFaceOwners, volPhi, cellVolumes] =
        views(mesh.boundaryMesh().faceOwners(), phi.internalVector(), mesh.cellVolumes());
    const auto faceFluxes = faceFlux.internalVector().view();
    const auto bFaceFlux = faceFlux.boundaryData().value().view();
    auto nBoundaryFaces = mesh.nBoundaryFaces();

    auto nProcBoundaryFaces = mesh.nProcBoundaryFaces();
    scalar maxCoNum = std::numeric_limits<scalar>::lowest();
    scalar meanCoNum = 0.0;
    // every internal face adds |F_f| to both of its cells
    accumulateFaceContributions(
        exec,
        loopStrategy,
        mesh,
        volPhi,
        NEON_LAMBDA(const localIdx i, const localIdx, const bool) {
            return NeoN::sqrt(faceFluxes[i] * faceFluxes[i]);
        },
        "computeCoNum::fluxInternal"
    );

    const auto atomic = atomicOps(exec);

    parallelFor(
        exec,
        {0, nBoundaryFaces + nProcBoundaryFaces},
        NEON_LAMBDA(const localIdx bfi) {
            auto own = boundaryFaceOwners[bfi];
            scalar flux = NeoN::sqrt(bFaceFlux[bfi] * bFaceFlux[bfi]);
            atomic(volPhi[own]) += flux;
        },
        "computeCoNum::fluxBoundary"
    );

    phi.correctBoundaryConditions();

    scalar maxValue {0.0};
    NeoN::Max<NeoN::scalar> maxReducer(maxValue);
    parallelReduce(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli, NeoN::scalar& lmax) {
            NeoN::scalar val = (volPhi[celli] / cellVolumes[celli]);
            if (val > lmax) lmax = val;
        },
        maxReducer
    );

    scalar totalPhi = 0.0;
    NeoN::Sum<NeoN::scalar> sumPhi(totalPhi);
    parallelReduce(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli, scalar& lsum) { lsum += volPhi[celli]; },
        sumPhi
    );

    scalar totalVol = 0.0;
    NeoN::Sum<NeoN::scalar> sumVol(totalVol);
    parallelReduce(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx celli, scalar& lsum) { lsum += cellVolumes[celli]; },
        sumVol
    );

    if (mesh.boundaryMesh().isDistributed())
    {
        mpi::allReduce(maxValue, mpi::ReduceOp::Max);
        std::array<scalar, 2> sums {totalPhi, totalVol};
        mpi::allReduce(std::span(sums), mpi::ReduceOp::Sum);
        totalPhi = sums[0];
        totalVol = sums[1];
    }

    maxCoNum = maxValue * 0.5 * dt;
    meanCoNum = 0.5 * (totalPhi / totalVol) * dt;

    return {maxCoNum, meanCoNum};
}

};
