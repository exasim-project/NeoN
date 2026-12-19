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
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"
#include "NeoN/core/mpi/operators.hpp"

namespace NeoN::finiteVolume::cellCentred
{

std::pair<scalar, scalar> computeCoNum(const SurfaceField<scalar>& faceFlux, const scalar dt)
{
    const UnstructuredMesh& mesh = faceFlux.mesh();
    const auto exec = faceFlux.exec();
    VolumeField<scalar> phi(exec, "phi", mesh, createCalculatedBCs<VolumeBoundary<scalar>>(mesh));
    fill(phi.internalVector(), 0.0);

    const auto [boundaryFaceOwners, volPhi, cellVolumes] =
        views(mesh.boundaryMesh().faceOwners(), phi.internalVector(), mesh.cellVolumes());
    const auto faceFluxes = faceFlux.internalVector().view();
    const auto bFaceFlux = faceFlux.boundaryData().value().view();
    const auto faces = ghostFaceAddressing(mesh);

    scalar maxCoNum = std::numeric_limits<scalar>::lowest();
    scalar meanCoNum = 0.0;
    // internal and processor faces, the ghost neighbour is not part of the result
    parallelFor(
        exec,
        {0, faces.nInternalAndProcFaces()},
        NEON_LAMBDA(const localIdx i) {
            const scalar faceFluxValue = faceFluxes[i];
            const scalar flux = Kokkos::sqrt(faceFluxValue * faceFluxValue);
            Kokkos::atomic_add(&volPhi[faces.owner(i)], flux);
            const auto nei = faces.neighbour(i);
            if (!faces.isGhost(nei)) Kokkos::atomic_add(&volPhi[nei], flux);
        },
        "computeCoNum::fluxInternal"
    );

    parallelFor(
        exec,
        {0, faces.nBoundaryFaces},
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

#ifdef NF_WITH_MPI_SUPPORT
    if (mesh.isDistributed())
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
